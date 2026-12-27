use std::{
    env,
    error::Error,
    fs,
    io::{self, Write},
    path::PathBuf,
};

const CONTEXT: usize = if cfg!(feature = "context-2k") {
    2048
} else {
    8192
};
const BATCH: usize = 64;
const MAX_NEW: usize = 128;

fn model_path() -> io::Result<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model");
    let entries = fs::read_dir(&dir).map_err(|err| {
        io::Error::new(err.kind(), format!("Cannot read {}: {err}", dir.display()))
    })?;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        // Downloaded filenames may retain the URL query string.
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let filename = name.split_once('?').map_or(name.as_ref(), |(file, _)| file);
        if filename.ends_with(".gguf") && path.is_file() {
            return Ok(path);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("No GGUF in {}", dir.display()),
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1).peekable();
    let serve = args.next_if(|a| a == "--server").is_some();
    let cpu = args.next_if(|arg| arg == "--cpu").is_some();
    let cpu = cpu || {
        let missing = !opencl::has_platform();
        if missing {
            eprintln!("No OpenCL platform detected. Using Rust CPU inference.");
        }
        missing
    };
    let prompt = args.collect::<Vec<_>>().join(" ");
    let path = model_path()?;
    eprintln!("Loading {}", path.display());
    let model = gguf::load(&fs::read(path)?)?;
    let tokenizer = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    if serve {
        let port = if prompt.is_empty() {
            8080
        } else {
            prompt.parse()?
        };
        return server::run(&model, &tokenizer, cpu, port);
    }
    let prompt = if prompt.is_empty() {
        "What is the capital of France?"
    } else {
        &prompt
    };
    let tokens = tokenizer.chat(prompt);
    if tokens.len() >= CONTEXT {
        return Err("Prompt too long".into());
    }
    let mut step: Box<dyn FnMut(usize, bool) -> ocl::Result<usize> + '_> = if cpu {
        let mut engine = cpu::Engine::new(&model.weights);
        Box::new(move |id, sample| Ok(engine.step(id, sample)))
    } else {
        let mut engine = opencl::Engine::new(&model.weights)?;
        Box::new(move |id, sample| engine.step(id, sample))
    };
    for &id in &tokens[..tokens.len() - 1] {
        step(id, false)?;
    }
    let mut id = *tokens.last().unwrap();
    let mut out = io::stdout().lock();
    for _ in 0..CONTEXT - tokens.len() {
        id = step(id, true)?;
        if matches!(id, 11 | 16 | 228) {
            break;
        }
        out.write_all(&tokenizer.decode(&model.tokens[id]))?;
        out.flush()?;
    }
    writeln!(out)?;
    Ok(())
}
mod cpu;
mod gguf;
mod opencl;
mod server;
mod tokenizer;

#[test]
#[ignore = "requires local Falcon H1 Tiny GGUF and an OpenCL device"]
fn opencl_matches_cpu_prefix() -> Result<(), Box<dyn Error>> {
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let tokenizer = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let mut prompt = tokenizer.chat("What is the capital of France?");
    let mut id = prompt.pop().unwrap();
    let mut cpu = cpu::Engine::new(&model.weights);
    let mut cl = opencl::Engine::new(&model.weights)?;
    for token in prompt {
        cpu.step(token, false);
        cl.step(token, false)?;
    }
    for i in 0..8 {
        let expected = cpu.step(id, true);
        id = cl.step(id, true)?;
        assert_eq!(id, expected, "generated token {i}");
    }
    Ok(())
}

#[test]
#[ignore = "requires local GGUF and an OpenCL device with enough memory for 64 slots"]
fn full_batch_and_slot_reuse() -> Result<(), Box<dyn Error>> {
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let mut engine = opencl::Engine::with_capacity(&model.weights, BATCH)?;
    let rows: Vec<_> = (0..BATCH).map(|i| (i, 0, 500 + i % 2)).collect();
    let first = engine.batch(&rows, true)?;
    assert_eq!(first.len(), 64);
    for i in 0..BATCH {
        assert_eq!(first[i], first[i % 2]);
    }
    let mixed = engine.batch(&[(63, 1, 700), (3, 0, 500), (1, 1, 700)], true)?;
    assert_eq!(mixed[0], mixed[2]);
    assert_eq!(mixed[1], first[0]);
    // Compare every full-tile lane and each possible tail against isolated runs.
    let mut expected = Vec::new();
    for i in 0..7 {
        expected.push(engine.batch(&[(0, 0, 800 + i)], true)?[0]);
    }
    let inputs: Vec<_> = (0..7).map(|i| (63 - i, 0, 800 + i)).collect();
    for n in 4..=7 {
        assert_eq!(engine.batch(&inputs[..n], true)?, expected[..n]);
    }
    assert!(engine.batch(&[(0, CONTEXT, 500)], false).is_err());
    assert!(engine.batch(&[(0, 0, 500), (0, 0, 501)], false).is_err());
    Ok(())
}

#[test]
#[ignore = "OpenCL throughput benchmark, requires local GGUF"]
fn stress_decode() -> Result<(), Box<dyn Error>> {
    use std::time::Instant;
    let model = gguf::load(&fs::read(model_path()?)?)?;
    let tok = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let mut engine = opencl::Engine::with_capacity(&model.weights, BATCH)?;
    for width in [1, 8, 32, BATCH] {
        let prompts: Vec<_> = (0..width)
            .map(|i| tok.chat(&format!("Write a long story about planet {}.", 100 + i)))
            .collect();
        let len = prompts[0].len();
        assert!(prompts.iter().all(|p| p.len() == len));
        let mut rows: Vec<_> = (0..width).map(|i| (i, 0, 0)).collect();
        // Warm both the prompt and decode paths, including device JIT.
        engine.batch(&rows, true)?;
        let start = Instant::now();
        let mut next = Vec::new();
        for (pos, _) in prompts[0].iter().enumerate() {
            for (slot, p, id) in &mut rows {
                *p = pos;
                *id = prompts[*slot][pos];
            }
            next = engine.batch(&rows, pos + 1 == len)?;
        }
        let first = start.elapsed().as_secs_f64();
        let mut samples = vec![];
        let mut stops = 0;
        let start = Instant::now();
        // Force a fixed number of steps even if a sequence emits EOS.
        for pos in len..len + 64 {
            for (slot, p, id) in &mut rows {
                *p = pos;
                *id = next[*slot] as usize;
                stops += usize::from(matches!(*id, 11 | 16 | 228));
            }
            let t = Instant::now();
            next = engine.batch(&rows, true)?;
            samples.push(t.elapsed());
        }
        let seconds = start.elapsed().as_secs_f64();
        samples.sort();
        println!(
            "streams={width} prompt={len} first={first:.3}s generated={} seconds={seconds:.3} per_stream={:.2} total={:.2} p50={:?} p95={:?} eos={stops}",
            64 * width,
            64. / seconds,
            (64 * width) as f64 / seconds,
            samples[31],
            samples[60]
        );
    }
    Ok(())
}
