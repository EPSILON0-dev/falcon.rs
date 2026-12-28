# Falcon H1 Tiny 90M

Place the Q8_0 GGUF in `model/`. Build from the repository root.
CUDA requires the NVIDIA driver and clang++ with NVPTX support on PATH.
The current kernels target SM 7.5 or newer. CPU inference needs neither.

```sh
cargo build --release --locked
target/release/falconrs --help
target/release/falconrs --device-list
target/release/falconrs --runtime cpu "Hello"
target/release/falconrs --turbo --benchmark
target/release/falconrs --turbo --benchmark --batch-size 64 --context-length 8192 --trace ids.json
```

With no runtime selected, the engine prefers CUDA and falls back to CPU.
CUDA flags and the decode benchmark require CUDA. One-shot prompts use one slot.
The server and benchmark default to 64 slots at 8192 tokens per slot
(2048 with the context-2k build feature). Turbo defaults to 256 slots at
2048 tokens. Both limits are independently adjustable and affect VRAM usage.

## HTTP

```sh
target/release/falconrs --turbo --server
```

In a second terminal:

```sh
python -B tests/batch.py 8080
python tests/stress.py 8080 256 32
```

The server listens on localhost by default. Binding to 0.0.0.0 exposes
the unauthenticated API on all IPv4 interfaces.

## RTX 4060 Ti 16 GB results

Aggregate decode tokens/s for 256 streams, 2K capacity, FP16 KV cache.
After warm-up, each stream processes a 20-token prompt followed by 64
timed decode steps, feeding back greedy predictions even after EOS.
The benchmark excludes model loading and prefill from decode throughput.
It does not measure a full context. GPU clocks and temperature were uncontrolled.

| CUDA options | Tokens/s |
|---|---:|
| --cuda-fast --cuda-graphs | 22612 |
| --cuda-fast --cuda-graphs --cuda-i8 | 29907 |
| --turbo | 31719, 31894, 31807 |
| --turbo --cuda-async | 29044 |

For the first two rows specify `--batch-size 256 --context-length 2048`.
HTTP with 256 simultaneous requests of 32 tokens each measured 20705
tokens/s including prefill and transport. Median first-token latency was 116 ms.

Turbo enables fast normalization, INT8 recurrent state and parallel CUDA
graphs. Graphs cache one prefill and one decode plan. New batch widths run
sequentially until repeated. The parallel plan overlaps attention and Mamba.
All 16384 token IDs matched sequential INT8 in the comparison run.

## Precision checks

INT8 recurrent state stores one FP32 scale per 64 values. It is independent
of KV cache precision. On 16 overlapping synthetic 512-token inputs, INT8
matched 8138 of 8192 greedy FP16 choices with identical input histories.
Free-running sequences may diverge. Even with FP16 KV, CPU and CUDA differed
on the second generated token for the planet-101 prompt.

```sh
cargo test --release
cargo test --release cuda_tests::cuda_ -- --ignored --test-threads=1
FALCON_BENCH_ARGS="--cuda-fast --cuda-parallel" TRACE=/tmp/fp.trace cargo test --release state_precision_trace -- --ignored
FALCON_BENCH_ARGS="--turbo" TRACE=/tmp/i8.trace cargo test --release state_precision_trace -- --ignored
```

Only the internal precision test uses these environment variables.
