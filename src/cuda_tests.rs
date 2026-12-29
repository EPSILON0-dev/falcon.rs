use super::*;
use std::env;
#[test]
#[ignore = "requires local Falcon H1 Tiny GGUF, clang with NVPTX, and a CUDA device"]
fn cuda_matches_cpu_prefix() -> Result<(), Box<dyn Error>> {
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let tokenizer = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let args =
        cli::Args::try_parse_from(["falconrs", "--runtime", "cuda", "--context-length", "2048"])?;
    let mut gpu = cuda::Engine::from_args(&model.weights, 1, 0, &args)?;
    for (text, count) in [
        ("What is the capital of France?", 8),
        ("Write a long story about planet 100.", 8),
        ("Write a long story about planet 101.", 1),
    ] {
        let mut prompt = tokenizer.chat(text);
        let mut id = prompt.pop().unwrap();
        let mut cpu = cpu::Engine::with_format(&model.weights, Some(cli::Format::Fp16));
        let mut pos = 0;
        for token in prompt {
            cpu.step(token, false);
            gpu.batch(&[(0, pos, token)], false)?;
            pos += 1;
        }
        for i in 0..count {
            let expected = cpu.step(id, true);
            id = gpu.batch(&[(0, pos, id)], true)?[0] as usize;
            pos += 1;
            assert_eq!(id, expected, "prompt {text:?}, generated token {i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires local GGUF, CUDA and enough GPU memory for 256 slots"]
fn cuda_full_batch_and_slot_reuse() -> Result<(), Box<dyn Error>> {
    let model = gguf::load(&fs::read(model_path()?)?)?;
    for format in ["fp16", "int8"] {
        let args = cli::Args::try_parse_from([
            "falconrs",
            "--runtime",
            "cuda",
            "--context-length",
            "260",
            "--kv-cache-format",
            format,
        ])?;
        let mut engine = cuda::Engine::from_args(&model.weights, 256, 0, &args)?;
        let rows: Vec<_> = (0..256).map(|i| (i, 0, 500 + i % 2)).collect();
        let first = engine.batch(&rows, true)?;
        for i in 0..256 {
            assert_eq!(first[i], first[i % 2]);
        }
        let mixed = engine.batch(&[(255, 1, 700), (3, 0, 500), (1, 1, 700)], true)?;
        assert_eq!(mixed[0], mixed[2]);
        assert_eq!(mixed[1], first[0]);
        let mut expected = Vec::new();
        for i in 0..7 {
            expected.push(engine.batch(&[(0, 0, 800 + i)], true)?[0]);
        }
        let inputs: Vec<_> = (0..7).map(|i| (255 - i, 0, 800 + i)).collect();
        for n in 4..=7 {
            assert_eq!(engine.batch(&inputs[..n], true)?, expected[..n]);
        }
        // Cross the shared-memory attention cutoff with reordered slots.
        for pos in 0..260 {
            let token = 500 + pos;
            let ids = engine.batch(&[(255, pos, token), (2, pos, token)], pos >= 255)?;
            if pos >= 255 {
                assert_eq!(ids[0], ids[1]);
            }
        }
        assert!(engine.batch(&[(0, 260, 500)], false).is_err());
        assert!(
            engine
                .batch(&[(255, 0, 500), (255, 0, 501)], false)
                .is_err()
        );
    }
    Ok(())
}

/// Batches above 256 rows, up to the slot limit, predict the same tokens as a
/// small batch. Positions cross an attention tile, and rows use other slots.
#[test]
#[ignore = "requires local GGUF, CUDA and enough GPU memory for 1024 slots"]
fn cuda_large_batch() -> Result<(), Box<dyn Error>> {
    const SLOTS: usize = crate::MAX_BATCH;
    const KINDS: usize = 7;
    const LEN: usize = 132;
    const CHUNK: usize = 4;
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let args = cli::Args::try_parse_from([
        "falconrs",
        "--runtime",
        "cuda",
        "--turbo",
        "--context-length",
        "140",
    ])?;
    let ids: Vec<_> = (0..KINDS)
        .map(|k| generated_ids(&tok, 300 + k as u64, LEN))
        .collect();
    let huge = cli::Args::try_parse_from([
        "falconrs",
        "--runtime",
        "cuda",
        "--turbo",
        "--context-length",
        "8192",
    ])?;
    let error = cuda::Engine::from_args(&model.weights, SLOTS, 0, &huge).err();
    let error = error.expect("1024 slots of 8192 tokens cannot fit");
    assert!(error.contains("need") && error.contains("int8"), "{error}");
    let mut engine = cuda::Engine::from_args(&model.weights, SLOTS, 0, &args)?;
    // Row r holds sequence r % KINDS in a slot counted from the top.
    let rows = |width: usize, pos: usize| -> Vec<_> {
        (0..width)
            .map(|r| (SLOTS - 1 - r, pos, ids[r % KINDS][pos]))
            .collect()
    };
    let mut run = |width: usize| -> Result<Vec<Vec<i32>>, String> {
        let mut out = Vec::new();
        for pos in 0..LEN {
            out.push(engine.batch(&rows(width, pos), true)?);
        }
        // Generated tokens are fed back on the GPU.
        let next: Vec<_> = (0..width)
            .map(|r| (SLOTS - 1 - r, LEN, out[LEN - 1][r] as usize))
            .collect();
        out.extend(
            engine
                .decode_chunk(&next, CHUNK)?
                .chunks(width)
                .map(<[i32]>::to_vec),
        );
        Ok(out)
    };
    let expected = run(KINDS)?;
    for width in [257, 600, SLOTS] {
        for (step, tokens) in run(width)?.iter().enumerate() {
            for (r, &token) in tokens.iter().enumerate() {
                assert_eq!(
                    token,
                    expected[step][r % KINDS],
                    "width {width}, step {step}, row {r}"
                );
            }
        }
    }
    Ok(())
}

/// More batch widths than the graph cache holds, then the same widths again,
/// sampling and not: every replayed or evicted shape must run all its rows.
#[test]
#[ignore = "requires local GGUF and CUDA"]
fn cuda_graph_cache() -> Result<(), Box<dyn Error>> {
    const SLOTS: usize = 96;
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let args = cli::Args::try_parse_from([
        "falconrs",
        "--runtime",
        "cuda",
        "--turbo",
        "--context-length",
        "16",
    ])?;
    let mut engine = cuda::Engine::from_args(&model.weights, SLOTS, 0, &args)?;
    // At position zero a prediction depends only on the token.
    let rows: Vec<_> = (0..SLOTS).map(|i| (i, 0, 500 + i % 5)).collect();
    let expected = engine.batch(&rows, true)?;
    let widths = (1..=80).chain((1..=80).rev()).chain([3, 90, 3, 90]);
    for (step, width) in widths.enumerate() {
        engine.batch(&rows[SLOTS - width..], false)?;
        let tokens = engine.batch(&rows[..width], true)?;
        assert_eq!(tokens, expected[..width], "step {step}, width {width}");
    }
    Ok(())
}

#[test]
#[ignore = "CUDA teacher-forced comparison; set TRACE to the output path"]
fn state_precision_trace() {
    let model = gguf::load(&fs::read(model_path().unwrap()).unwrap()).unwrap();
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let options = env::var("FALCON_BENCH_ARGS").unwrap_or_default();
    let args = cli::Args::try_parse_from(
        ["falconrs", "--runtime", "cuda", "--context-length", "512"]
            .into_iter()
            .chain(options.split_whitespace()),
    )
    .unwrap();
    let mut engine = cuda::Engine::from_args(&model.weights, 16, 0, &args).unwrap();
    let mut ids = Vec::new();
    for i in 0..100 {
        tok.encode(&format!("Chapter {i}. The explorers arrived on a distant planet and found a river. What would they discover next? "),&mut ids);
    }
    let mut trace = vec![];
    for pos in 0..512 {
        let rows: Vec<_> = (0..16).map(|i| (i, pos, ids[pos + i * 37])).collect();
        trace.extend(engine.batch(&rows, true).unwrap());
    }
    fs::write(env::var("TRACE").unwrap(), format!("{trace:?}")).unwrap();
}

/// Deterministic English text that does not repeat: sentences with changing
/// names, places, things and numbers. A seed always gives the same token ids.
fn generated_ids(tok: &tokenizer::Tokenizer, seed: u64, len: usize) -> Vec<usize> {
    const NAMES: [&str; 12] = [
        "Alice", "Bruno", "Chen", "Dagmar", "Emeka", "Farid", "Greta", "Hiro", "Ines", "Jonas",
        "Kavya", "Liam",
    ];
    const PLACES: [&str; 12] = [
        "Lisbon",
        "the harbour",
        "Nairobi",
        "a mountain village",
        "Osaka",
        "the old library",
        "Quito",
        "the research station",
        "Warsaw",
        "a desert camp",
        "Tromso",
        "the city market",
    ];
    const THINGS: [&str; 12] = [
        "copper wire",
        "seed samples",
        "telescopes",
        "bread loaves",
        "water filters",
        "maps",
        "violins",
        "solar panels",
        "letters",
        "bicycles",
        "glass jars",
        "engines",
    ];
    const TOPICS: [&str; 12] = [
        "astronomy",
        "cooking",
        "tax law",
        "marine biology",
        "chess",
        "architecture",
        "medicine",
        "music theory",
        "geology",
        "software",
        "farming",
        "history",
    ];
    // SplitMix64.
    let mut state = seed;
    let mut next = move |bound: usize| {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % bound as u64) as usize
    };
    let mut ids = Vec::with_capacity(len + 64);
    for i in 1.. {
        if ids.len() >= len {
            break;
        }
        let name = NAMES[next(NAMES.len())];
        let other = NAMES[next(NAMES.len())];
        let place = PLACES[next(PLACES.len())];
        let thing = THINGS[next(THINGS.len())];
        let topic = TOPICS[next(TOPICS.len())];
        let (count, year) = (next(9000) + 2, next(300) + 1780);
        let text = match next(6) {
            0 => format!("{name} carried {count} {thing} to {place} in {year}. "),
            1 => format!("Note {i}: \"Who studies {topic} at {place}?\" asked {other}. "),
            2 => format!(
                "The price of {thing} rose by {}% while {name} was away. ",
                count % 97
            ),
            3 => format!("\n\nChapter {i}. {name} and {other} argued about {topic} all night. "),
            4 => format!("In {place}, the ledger lists {thing}: {count}, checked by {name}. "),
            _ => format!(
                "If {other} has {count} {thing} and sells {}, how many remain? ",
                count / 3
            ),
        };
        tok.encode(&text, &mut ids);
    }
    ids.truncate(len);
    ids
}

#[test]
#[ignore = "CUDA long-context teacher-forced trace; set TRACE to the output path"]
fn long_context_trace() {
    const SLOTS: usize = 8;
    let model = gguf::load(&fs::read(model_path().unwrap()).unwrap()).unwrap();
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let options = env::var("FALCON_BENCH_ARGS").unwrap_or_default();
    let len: usize = env::var("TRACE_LEN").map_or(4200, |v| v.parse().unwrap());
    let args = cli::Args::try_parse_from(
        ["falconrs", "--runtime", "cuda", "--context-length", "8192"]
            .into_iter()
            .chain(options.split_whitespace()),
    )
    .unwrap();
    let ids: Vec<_> = (0..SLOTS)
        .map(|slot| generated_ids(&tok, slot as u64, len))
        .collect();
    let mut engine = cuda::Engine::from_args(&model.weights, SLOTS, 0, &args).unwrap();
    let mut trace = Vec::with_capacity(len * SLOTS);
    for pos in 0..len {
        let rows: Vec<_> = (0..SLOTS).map(|i| (i, pos, ids[i][pos])).collect();
        trace.extend(engine.batch(&rows, true).unwrap());
    }
    fs::write(env::var("TRACE").unwrap(), format!("{trace:?}")).unwrap();
}

/// Slots at very different positions in one batch must produce the same tokens
/// as each sequence run alone and as the same batch in another row order.
/// Set LENGTHS_TRACE to also save the tokens. Options: FALCON_BENCH_ARGS
/// (default --turbo). Both KV cache formats are tested.
#[test]
#[ignore = "requires local GGUF, CUDA and a few minutes"]
fn cuda_attention_lengths() -> Result<(), Box<dyn Error>> {
    // Sequence length at the first compared prediction, around the block edges
    // of the kernel. Later steps also cross 64, 128, 256, 512, 2048 and 4096.
    const LENGTHS: [usize; 16] = [
        1, 31, 32, 33, 63, 65, 127, 128, 129, 255, 256, 257, 511, 513, 2047, 4095,
    ];
    const SLOTS: usize = LENGTHS.len();
    const STEPS: usize = 8;
    const SOLO_PREFILL: usize = 513;
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let options = env::var("FALCON_BENCH_ARGS").unwrap_or_else(|_| "--turbo".into());
    let ids: Vec<_> = LENGTHS
        .iter()
        .enumerate()
        .map(|(i, &n)| generated_ids(&tok, 100 + i as u64, n + STEPS - 1))
        .collect();
    // The row and slot order of the second copy.
    let order: Vec<usize> = (0..SLOTS).map(|j| (7 * j + 3) % SLOTS).collect();
    let mut trace = Vec::new();
    let mut failures = Vec::new();
    for format in ["fp16", "int8"] {
        let args = cli::Args::try_parse_from(
            [
                "falconrs",
                "--runtime",
                "cuda",
                "--context-length",
                "8192",
                "--kv-cache-format",
                format,
            ]
            .into_iter()
            .chain(options.split_whitespace()),
        )?;
        // Slots 0.. hold the sequences in order, SLOTS.. a permuted copy and
        // 2 * SLOTS.. the copy that is predicted alone.
        let mut engine = cuda::Engine::from_args(&model.weights, 3 * SLOTS, 0, &args)?;
        let copies: Vec<usize> = (0..SLOTS)
            .chain(order.iter().copied())
            .chain(0..SLOTS)
            .collect();
        // Short sequences of the last copy are also prefilled alone. The long
        // ones would double the run time, so they share the common prefill.
        let solo = |slot: usize, i: usize| slot >= 2 * SLOTS && LENGTHS[i] <= SOLO_PREFILL;
        for i in 0..SLOTS {
            for pos in 0..LENGTHS[i] - 1 {
                if solo(2 * SLOTS + i, i) {
                    engine.batch(&[(2 * SLOTS + i, pos, ids[i][pos])], false)?;
                }
            }
        }
        // Prefill the rest together. A sequence leaves when its prefix ends.
        for pos in 0..LENGTHS[SLOTS - 1] - 1 {
            let rows: Vec<_> = copies
                .iter()
                .enumerate()
                .filter(|&(slot, &i)| !solo(slot, i) && pos < LENGTHS[i] - 1)
                .map(|(slot, &i)| (slot, pos, ids[i][pos]))
                .collect();
            engine.batch(&rows, false)?;
        }
        let row = |slot: usize, i: usize, step: usize| {
            let pos = LENGTHS[i] - 1 + step;
            (slot, pos, ids[i][pos])
        };
        let mut mixed = Vec::new();
        for step in 0..STEPS {
            let rows: Vec<_> = (0..SLOTS).map(|i| row(i, i, step)).collect();
            let forward = engine.batch(&rows, true)?;
            let rows: Vec<_> = (0..SLOTS).map(|j| row(SLOTS + j, order[j], step)).collect();
            let shuffled = engine.batch(&rows, true)?;
            for (j, &i) in order.iter().enumerate() {
                if shuffled[j] != forward[i] {
                    failures.push(format!(
                        "{format} n={} step {step}: row order changes {} to {}",
                        LENGTHS[i], forward[i], shuffled[j]
                    ));
                }
            }
            for i in 0..SLOTS {
                let alone = engine.batch(&[row(2 * SLOTS + i, i, step)], true)?[0];
                if alone != forward[i] {
                    failures.push(format!(
                        "{format} n={} step {step}: alone {alone}, in the batch {}",
                        LENGTHS[i], forward[i]
                    ));
                }
            }
            mixed.push(forward);
        }
        trace.extend(mixed.concat());
    }
    if let Ok(path) = env::var("LENGTHS_TRACE") {
        fs::write(path, format!("{trace:?}"))?;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Split-K makes the attention grid depend on the longest row, so a captured graph
/// belongs to (rows, splits). At one batch width a long row leaves and a longer or
/// shorter one enters, and a decode chunk replays a cached graph while a row
/// crosses a tile. Every token must equal the sequence predicted alone, with
/// both KV cache formats.
#[test]
#[ignore = "requires local GGUF and CUDA"]
fn cuda_attention_split_buckets() -> Result<(), Box<dyn Error>> {
    // Sequence length at the first prediction: two short ones, then lengths that
    // take 4 (and 5 inside the chunk), 5 and 12 tiles.
    const LENGTHS: [usize; 5] = [10, 12, 510, 600, 1500];
    const SLOTS: usize = LENGTHS.len();
    const STEPS: usize = 4;
    const CHUNK: usize = 8;
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let ids: Vec<_> = (0..SLOTS)
        .map(|i| generated_ids(&tok, 200 + i as u64, LENGTHS[i] + 6 * STEPS))
        .collect();
    for format in ["fp16", "int8"] {
        let args = cli::Args::try_parse_from([
            "falconrs",
            "--runtime",
            "cuda",
            "--turbo",
            "--context-length",
            "2048",
            "--kv-cache-format",
            format,
        ])?;
        // Slots 0.. are predicted in pairs, SLOTS.. hold copies predicted alone,
        // and two spare slots.
        let mut engine = cuda::Engine::from_args(&model.weights, 2 * SLOTS + 2, 0, &args)?;
        let mut next = [0; SLOTS];
        for i in 0..SLOTS {
            next[i] = LENGTHS[i] - 1;
            for pos in 0..next[i] {
                engine.batch(&[(i, pos, ids[i][pos])], false)?;
                engine.batch(&[(SLOTS + i, pos, ids[i][pos])], false)?;
            }
        }
        // The long row changes: none, 600, none, 1500, 600, none.
        for pair in [[0, 1], [0, 3], [0, 1], [0, 4], [0, 3], [0, 1]] {
            let start = next;
            let batched: Vec<_> = (0..STEPS)
                .map(|step| {
                    let rows = pair.map(|i| (i, start[i] + step, ids[i][start[i] + step]));
                    engine.batch(&rows, true)
                })
                .collect::<Result<_, _>>()?;
            for (j, &i) in pair.iter().enumerate() {
                for (step, tokens) in batched.iter().enumerate() {
                    let pos = start[i] + step;
                    let alone = engine.batch(&[(SLOTS + i, pos, ids[i][pos])], true)?[0];
                    assert_eq!(
                        tokens[j], alone,
                        "{format} {pair:?}, slot {i}, position {pos}"
                    );
                }
                next[i] += STEPS;
            }
        }
        // Generated tokens are fed back on the GPU while the row crosses 512 positions.
        let pair = [1, 2];
        let rows = pair.map(|i| (i, next[i], ids[i][next[i]]));
        // Capture the chunk's shape, two rows and eight splits, on the spare slots,
        // so that the chunk replays a cached graph.
        let last = next[2] + CHUNK - 1;
        engine.batch(&[(2 * SLOTS, last, 0), (2 * SLOTS + 1, 0, 0)], true)?;
        let before = engine.cached_steps;
        let chunk = engine.decode_chunk(&rows, CHUNK)?;
        assert_eq!(
            engine.cached_steps - before,
            CHUNK,
            "{format}: not replayed"
        );
        for (j, &i) in pair.iter().enumerate() {
            let mut id = ids[i][next[i]];
            for step in 0..CHUNK {
                id = engine.batch(&[(SLOTS + i, next[i] + step, id)], true)?[0] as usize;
                assert_eq!(
                    chunk[step * 2 + j] as usize,
                    id,
                    "{format} chunk, slot {i}, step {step}"
                );
            }
        }
    }
    Ok(())
}

// The text of LOGITS_TEXT (paths separated by ':'), cut into `streams` pieces of
// `len` tokens spread evenly over it.
fn logit_streams(tok: &tokenizer::Tokenizer, streams: usize, len: usize) -> Vec<Vec<usize>> {
    let mut ids = Vec::new();
    for path in env::var("LOGITS_TEXT").unwrap().split(':') {
        tok.encode(&fs::read_to_string(path).unwrap(), &mut ids);
    }
    let step = ids.len() / streams;
    assert!(step >= len, "text has only {} tokens", ids.len());
    (0..streams)
        .map(|i| ids[i * step..i * step + len].to_vec())
        .collect()
}

const CPU_STREAMS: usize = 4;
const CPU_POSITIONS: usize = 256;
const STREAMS: usize = 16;
const POSITIONS: usize = 512;

/// CPU logits of the first positions of the first streams of logit_quality,
/// written to CPU_LOGITS; with CPU_MXFP8 set, of the e4m3 emulation.
#[test]
#[ignore = "slow CPU reference; set CPU_LOGITS and LOGITS_TEXT"]
fn cpu_logits() {
    let model = gguf::load(&fs::read(model_path().unwrap()).unwrap()).unwrap();
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let ids = logit_streams(&tok, STREAMS, POSITIONS + 1);
    cpu::mxfp8::ENABLED.store(
        env::var("CPU_MXFP8").is_ok(),
        std::sync::atomic::Ordering::Relaxed,
    );
    let out: Vec<f32> = std::thread::scope(|scope| {
        let threads: Vec<_> = ids[..CPU_STREAMS]
            .iter()
            .map(|ids| {
                let weights = &model.weights;
                scope.spawn(move || {
                    let mut engine = cpu::Engine::with_format(weights, Some(cli::Format::Fp16));
                    let mut out = Vec::new();
                    for &id in &ids[..CPU_POSITIONS] {
                        engine.step(id, true);
                        out.extend_from_slice(&engine.logits);
                    }
                    out
                })
            })
            .collect();
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect()
    });
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(env::var("CPU_LOGITS").unwrap(), bytes).unwrap();
}

#[derive(Default, Clone)]
struct Difference {
    rows: usize,
    cosine: f64,
    min_cosine: f64,
    top1: usize,
    abs: f64,
    max_abs: f64,
    kl: f64,
}

// Log-probabilities, and the argmax as the greedy kernel takes it.
fn log_softmax(logits: &[f32]) -> (Vec<f64>, usize) {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v >= logits[best] {
            best = i;
        }
    }
    let peak = f64::from(logits[best]);
    let total: f64 = logits.iter().map(|&v| (f64::from(v) - peak).exp()).sum();
    let shift = peak + total.ln();
    (logits.iter().map(|&v| f64::from(v) - shift).collect(), best)
}

impl Difference {
    fn add(&mut self, a: &[f32], b: &[f32], pa: &(Vec<f64>, usize), pb: &(Vec<f64>, usize)) {
        let (mut dot, mut aa, mut bb, mut kl) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..a.len() {
            let (x, y) = (f64::from(a[i]), f64::from(b[i]));
            dot += x * y;
            aa += x * x;
            bb += y * y;
            self.abs += (x - y).abs() / a.len() as f64;
            self.max_abs = self.max_abs.max((x - y).abs());
            kl += pa.0[i].exp() * (pa.0[i] - pb.0[i]);
        }
        let cosine = dot / (aa * bb).sqrt();
        self.min_cosine = if self.rows == 0 {
            cosine
        } else {
            self.min_cosine.min(cosine)
        };
        self.cosine += cosine;
        self.kl += kl;
        self.top1 += usize::from(pa.1 == pb.1);
        self.rows += 1;
    }
}

/// Teacher-forced logits of several engines on the same text, compared with the
/// first LOGITS_REFS of them. LOGITS_CONFIGS: "name=options;...". LOGITS_CPU:
/// "name=file;..." of cpu_logits, compared on the positions they hold.
#[test]
#[ignore = "CUDA logit comparison; set LOGITS_CONFIGS and LOGITS_TEXT"]
fn logit_quality() {
    let model = gguf::load(&fs::read(model_path().unwrap()).unwrap()).unwrap();
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let ids = logit_streams(&tok, STREAMS, POSITIONS + 1);
    let mut names = Vec::new();
    let mut engines = Vec::new();
    for config in env::var("LOGITS_CONFIGS").unwrap().split(';') {
        let (name, options) = config.split_once('=').unwrap();
        let args = cli::Args::try_parse_from(
            ["falconrs", "--runtime", "cuda", "--context-length", "512"]
                .into_iter()
                .chain(options.split_whitespace()),
        )
        .unwrap();
        names.push(name.to_string());
        engines.push(cuda::Engine::from_args(&model.weights, STREAMS, 0, &args).unwrap());
    }
    let files = env::var("LOGITS_CPU").unwrap_or_default();
    let mut cpu_files = Vec::new();
    for file in files.split(';').filter(|f| !f.is_empty()) {
        let (name, path) = file.split_once('=').unwrap();
        names.push(name.to_string());
        let values: Vec<f32> = fs::read(path)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        cpu_files.push(values);
    }
    let refs: usize = env::var("LOGITS_REFS").map_or(1, |v| v.parse().unwrap());
    let n = names.len();
    // Over all positions, and over the positions the CPU files hold.
    let mut all = vec![[Difference::default(), Difference::default()]; refs * n];
    let mut nll = vec![[(0f64, 0usize); 2]; n];
    let vocab = 32768;
    for pos in 0..POSITIONS {
        let rows: Vec<_> = (0..STREAMS).map(|i| (i, pos, ids[i][pos])).collect();
        let logits: Vec<Vec<f32>> = engines
            .iter_mut()
            .map(|e| {
                e.batch(&rows, true).unwrap();
                e.logits(STREAMS).unwrap()
            })
            .collect();
        for row in 0..STREAMS {
            let on_cpu = !cpu_files.is_empty() && row < CPU_STREAMS && pos < CPU_POSITIONS;
            let of = |c: usize| -> Option<&[f32]> {
                if c < logits.len() {
                    Some(&logits[c][row * vocab..(row + 1) * vocab])
                } else {
                    let at = (row * CPU_POSITIONS + pos) * vocab;
                    on_cpu.then(|| &cpu_files[c - logits.len()][at..at + vocab])
                }
            };
            let probs: Vec<_> = (0..n).map(|c| of(c).map(log_softmax)).collect();
            let next = ids[row][pos + 1];
            for c in 0..n {
                let Some(p) = &probs[c] else { continue };
                // The second set holds the positions of the CPU files.
                for (set, sum) in nll[c].iter_mut().enumerate() {
                    if set == 0 || on_cpu {
                        sum.0 -= p.0[next];
                        sum.1 += 1;
                    }
                }
                for r in 0..refs {
                    if r != c {
                        let (a, b) = (of(r).unwrap(), of(c).unwrap());
                        let pa = probs[r].as_ref().unwrap();
                        for (set, difference) in all[r * n + c].iter_mut().enumerate() {
                            if set == 0 || on_cpu {
                                difference.add(a, b, pa, p);
                            }
                        }
                    }
                }
            }
        }
    }
    for (set, label) in ["all positions", "positions of the CPU files"]
        .iter()
        .enumerate()
    {
        if set == 1 && cpu_files.is_empty() {
            break;
        }
        println!("== {label}");
        for c in 0..n {
            let (sum, count) = nll[c][set];
            if count > 0 {
                println!(
                    "next-token perplexity {:14} {:.4} (NLL {:.4}, {count} positions)",
                    names[c],
                    (sum / count as f64).exp(),
                    sum / count as f64
                );
            }
        }
        for r in 0..refs {
            for c in 0..n {
                let d = &all[r * n + c][set];
                if d.rows == 0 {
                    continue;
                }
                let rows = d.rows as f64;
                println!(
                    "{:14} vs {:6} cos mean {:.6} min {:.4} top1 {:6.2}% |diff| mean {:.4} max {:7.3} KL {:.5} ({} rows)",
                    names[c],
                    names[r],
                    d.cosine / rows,
                    d.min_cosine,
                    100. * d.top1 as f64 / rows,
                    d.abs / rows,
                    d.max_abs,
                    d.kl / rows,
                    d.rows
                );
            }
        }
    }
}
