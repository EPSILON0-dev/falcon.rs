# Falcon H1 Tiny 90M

Run `make build` for a release build or `make benchmark` to build, fetch
the model if missing and benchmark Turbo. Use `make download-model` for
the weights alone (requires wget). `make clean` keeps the model.
Override the benchmark options with e.g.
`make benchmark BENCH_ARGS="--turbo --batch-size 64 --context-length 8192"`.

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
CUDA accepts up to 1024 slots; on a 16 GB card 1024 slots fit at 1024 tokens
each, but not at 2048.

`--benchmark-position P` runs the 64 timed steps at positions P..P+63
instead of right after the prompt, to measure decode speed with a long
context (P + 64 must not exceed the context length). The skipped KV cache
positions are zero, so this measures speed, not generated text.

Before the prompt, the benchmark runs one step at the last position of each
timed chunk, so their graphs are captured outside the timer. Binaries without
this pay one capture, or a whole `--sync-every` chunk without a graph, inside
the timed window at late positions; compare `chunk_p50` with them.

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
graphs. The 64 most recently used graphs are kept, one per batch width, split
count and prefill or sampling step, and a new shape is captured the first time
it appears. The parallel plan overlaps attention and Mamba.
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

## Experimental FP16 projections

Compare `--turbo --benchmark` with `--turbo --benchmark --cuda-fp16`
on SM 8.0+. The latter expands the same Q8_0 weights once during loading,
stores projection inputs in FP16 and accumulates in FP32. Turbo retains
INT8 Mamba state and FP16 KV in both runs. Loading is outside the timer.

| Slots | INT8 tokens/s | FP16 tokens/s |
|---|---:|---:|
| 256 | 32055, 31759 | 24806, 25070 |
| 64 | 19872 | 18625 |

256-slot order was INT8, FP16, FP16, INT8. All runs used 2048 capacity.
The FP16 HTTP test matched isolated outputs for 68 concurrent requests.
This checks batching consistency, not quality against a full-precision model.

`python tests/attention.py` compiles the attention kernels and compares their
output before quantization with FP64 attention, with single and split-K
launches, for FP16 and INT8 KV (it needs numpy, clang++ and the GPU).

## GPU feedback between decode steps

`target/release/falconrs --turbo --benchmark --sync-every 8` uploads the
fixed batch once per chunk. Greedy updates token IDs and positions on GPU.
The host queues one launch per step and reads the whole chunk once.
N ranges from 1 (default) to 64. Timing percentiles describe chunks,
including a shorter final chunk if needed. HTTP still advances every token.

On the RTX 4060 Ti, two passes at 256 slots averaged 32074, 32003 and
32125 aggregate tokens/s for N=1, 8 and 64 respectively. All 16384 token
IDs matched the pre-change trace, including a separate N=7 tail test.
At one slot, N=1 and 64 averaged 218.8 and 223.5 tokens/s.
