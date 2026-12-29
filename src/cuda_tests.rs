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

#[test]
#[ignore = "requires local GGUF and CUDA"]
fn cuda_fp16_key_tiles_match_linear_layout() -> Result<(), Box<dyn Error>> {
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let mut reference = Vec::new();
    // A non-multiple of 32 uses linear keys. Exercise the last tile of
    // the aligned layout and the switch to global attention scratch.
    for capacity in ["289", "288"] {
        let args = cli::Args::try_parse_from([
            "falconrs",
            "--turbo",
            "--context-length",
            capacity,
            "--kv-cache-format",
            "fp16",
        ])?;
        let mut engine = cuda::Engine::from_args(&model.weights, 16, 0, &args)?;
        let mut trace = Vec::new();
        for pos in 0..288 {
            let rows = [(15, pos, 500 + pos), (0, pos, 1000 + pos)];
            trace.extend(engine.batch(&rows, true)?);
        }
        if capacity == "289" {
            reference = trace;
        } else {
            assert_eq!(trace, reference);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires local GGUF and CUDA"]
fn megakernel_matches_staged_decode() -> Result<(), Box<dyn Error>> {
    let model = gguf::load(&fs::read(model_path()?)?)?;
    for format in ["fp16", "int8"] {
        let mut args =
            cli::Args::try_parse_from(["falconrs", "--turbo", "--kv-cache-format", format])?;
        let mut staged = cuda::Engine::from_args(&model.weights, 16, 0, &args)?;
        args.megakernel = true;
        let mut fused = cuda::Engine::from_args(&model.weights, 16, 0, &args)?;
        for engine in [&mut staged, &mut fused] {
            engine.batch(&[(15, 0, 500), (2, 0, 501)], false)?;
        }
        // Reorder active slots, add a new stream and exercise device-side feedback.
        let rows = [(2, 1, 600), (15, 1, 601), (7, 0, 602)];
        assert_eq!(
            fused.decode_chunk(&rows, 7)?,
            staged.decode_chunk(&rows, 7)?
        );
        let reset = [(7, 0, 503), (15, 8, 504)];
        assert_eq!(fused.batch(&reset, true)?, staged.batch(&reset, true)?);
    }
    Ok(())
}
