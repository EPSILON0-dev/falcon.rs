# falcon.rs

A Rust inference engine for **Falcon-H1-Tiny-90M-Instruct**. It runs the Q8_0 GGUF on NVIDIA GPUs with custom CUDA kernels or on a CPU with a Rust reference implementation.

On an RTX 4060 Ti 16 GB, the engine reached **~32,000 aggregate decode tokens/s** across 256 concurrent sequences. That's about **125 tokens/s per sequence** on a short prompt. [See the benchmark setup and trade-offs](BENCHMARK.md).

> This is just a vibe-coded “what if?” experiment. It’s nowhere near useful or polished. It should go without saying: _don't use this anywhere near production_.

## Quick start

On Linux, install Rust with Cargo, Make and wget. For GPU inference, you'll also need an NVIDIA driver and `clang++` with the NVPTX backend on your PATH. The engine compiles CUDA kernels to PTX at startup. No `nvcc` is required.

```sh
git clone https://github.com/EPSILON0-dev/falcon.rs.git
cd falcon.rs
make build
make download-model
./target/release/falconrs --device-list
./target/release/falconrs "What is the capital of France?"
```

The download target fetches the [Q8_0 weights from TII](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct-GGUF) into `model/`. Keep a single GGUF there. The loader expects this specific architecture and tensor layout.

The engine selects CUDA when available and otherwise uses CPU. Use `--runtime cpu` or `--runtime cuda` to choose explicitly. CUDA kernels target SM 7.5 or newer, with INT8 Tensor Core projections on SM 8.0+ for capacities of at least 16 slots.

## Serve requests

```sh
./target/release/falconrs --turbo --server
```

Turbo enables parallel normalization, INT8 recurrent state and CUDA Graphs with overlapping attention and Mamba branches. It defaults to 256 slots with 2,048 tokens each and takes up to 1,024. For longer conversations, trade concurrency for context:

```sh
./target/release/falconrs --turbo --server --batch-size 64 --context-length 8192
./target/release/falconrs --turbo --server --batch-size 1024 --context-length 1024
```

Each slot's budget includes the prompt and generated tokens. Both limits affect VRAM use. Turbo needs about 12 KiB per slot and context position, plus 2 MiB per slot; the engine reports when a configuration does not fit. INT8 recurrent state can change predictions independently of the KV cache format.

Send a streaming chat request from another terminal:

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "falcon-h1-tiny-90m",
    "messages": [{"role": "user", "content": "Explain a GPU warp in two sentences."}],
    "max_tokens": 64,
    "stream": true
  }'
```

The server supports a subset of the OpenAI chat and text completion APIs, plus `/v1/models`, `/health` and native `/completion`. Decoding is greedy. The API has no authentication and binds to localhost by default.

## Reproduce the measurements

```sh
make benchmark
make benchmark BENCH_ARGS="--turbo --batch-size 64 --context-length 8192"
```

The decode benchmark warms up the engine, processes a 20-token prompt and times 64 generation steps per slot, continuing past EOS. It reports time to first token separately. A configured 8K context still uses the same short prompt.

To include prompt processing, streaming and HTTP overhead, start the Turbo server and run:

```sh
python3 tests/stress.py 8080 256 32
```

That workload measured **~20,700 aggregate tokens/s** on the same GPU. Results depend on prompt length, concurrency, GPU clocks and client overhead.

Run `./target/release/falconrs --help` for all options. Use `cargo test --release` for unit tests. [BENCHMARK.md](BENCHMARK.md) covers GPU checks, precision comparisons and experimental flags.
