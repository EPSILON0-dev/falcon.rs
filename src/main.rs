mod cli;
use clap::Parser;
use std::{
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
    let args = cli::Args::parse();
    let target = args.select()?;
    if args.device_list {
        return Ok(());
    }
    let port = args.server.then(|| args.port()).transpose()?;
    let context = args.context_length as usize;
    let prompt = args.prompt.join(" ");
    let path = model_path()?;
    eprintln!("Loading {}", path.display());
    let model = gguf::load(&fs::read(path)?)?;
    let tokenizer = tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    if args.benchmark {
        return benchmark(
            &model,
            &tokenizer,
            &args,
            target.ok_or("Benchmark requires CUDA")?,
            args.trace.as_deref(),
        );
    }
    if let Some(port) = port {
        return server::run(&model, &tokenizer, target, &args, port);
    }
    let prompt = if prompt.is_empty() {
        "What is the capital of France?"
    } else {
        &prompt
    };
    let tokens = tokenizer.chat(prompt);
    if tokens.len() >= context {
        return Err("Prompt too long".into());
    }
    let mut step: Box<dyn FnMut(usize, bool) -> Result<usize, String> + '_> =
        if let Some(device) = target {
            let mut engine = cuda::Engine::from_args(&model.weights, 1, device, &args)?;
            Box::new(move |id, sample| engine.step(id, sample))
        } else {
            let mut engine = cpu::Engine::with_format(&model.weights, args.kv_cache_format);
            Box::new(move |id, sample| Ok(engine.step(id, sample)))
        };
    for &id in &tokens[..tokens.len() - 1] {
        step(id, false)?;
    }
    let mut id = *tokens.last().unwrap();
    let mut out = io::stdout().lock();
    for _ in 0..context - tokens.len() {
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
mod cuda;
mod gguf;
mod server;
mod tokenizer;

#[cfg(test)]
mod cuda_tests;

fn benchmark(
    model: &gguf::Model,
    tok: &tokenizer::Tokenizer,
    args: &cli::Args,
    target: usize,
    trace_path: Option<&std::path::Path>,
) -> Result<(), Box<dyn Error>> {
    use std::time::Instant;
    let width = args.batch_size as usize;
    {
        let mut engine = cuda::Engine::from_args(&model.weights, width, target, args)?;
        let prompts: Vec<_> = (0..width)
            .map(|i| tok.chat(&format!("Write a long story about planet {}.", 100 + i)))
            .collect();
        let len = prompts[0].len();
        assert!(prompts.iter().all(|p| p.len() == len));
        let timed_start = if args.full_context { 1960 - 1 } else { len };
        let end = timed_start + 64;
        if end > args.context_length as usize {
            return Err(format!("Benchmark requires at least {end} context tokens").into());
        }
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
        let mut trace = vec![];
        // Force a fixed number of steps even if a sequence emits EOS.
        let interval = args.sync_every.unwrap_or(1) as usize;
        let mut pos = len;
        let mut start = Instant::now();
        while pos < end {
            if pos == timed_start {
                start = Instant::now();
            }
            let boundary = if pos < timed_start { timed_start } else { end };
            let steps = interval.min(boundary - pos);
            for (slot, p, id) in &mut rows {
                *p = pos;
                *id = next[*slot] as usize;
            }
            let t = Instant::now();
            let chunk = engine.decode_chunk(&rows, steps)?;
            let elapsed = t.elapsed();
            let split = chunk.len() - width;
            pos += steps;
            if pos <= timed_start {
                next.copy_from_slice(&chunk[split..]);
                continue;
            }
            samples.push(elapsed);
            stops += next
                .iter()
                .chain(&chunk[..split])
                .filter(|&&id| matches!(id, 11 | 16 | 228))
                .count();
            next.copy_from_slice(&chunk[split..]);
            trace.extend_from_slice(&chunk);
        }
        let seconds = start.elapsed().as_secs_f64();
        samples.sort();
        if let Some(path) = trace_path {
            fs::write(path, format!("{trace:?}"))?;
        }
        println!(
            "streams={width} prompt={len} context_before_decode={timed_start} first={first:.3}s generated={} seconds={seconds:.3} per_stream={:.2} total={:.2} sync_every={interval} chunk_p50={:?} chunk_p95={:?} eos={stops}",
            64 * width,
            64. / seconds,
            (64 * width) as f64 / seconds,
            samples[(samples.len() - 1) / 2],
            samples[(samples.len() * 95).div_ceil(100) - 1]
        );
    }
    Ok(())
}
