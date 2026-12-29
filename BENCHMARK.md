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

## Combined projections and tiled FP16 keys

RTX 4060 Ti, `--turbo --benchmark --batch-size N`, default FP16 KV,
2048 capacity, 20 prompt tokens and 64 decode steps. A is the build
with warp-based INT8 KV packing. B additionally combines Q/K/V and
FFN up/gate projections and tiles FP16 keys by 32 positions. Each
batch size ran in A, B, B, A order. Rates are aggregate decode tokens/s.

| Slots | A | B | Mean change |
|---|---:|---:|---:|
| 256 | 30229, 29900 | 32428, 32873 | +8.6% |
| 64 | 19166, 19290 | 22317, 21986 | +15.2% |
| 16 | 6069, 5970 | 7441, 7523 | +24.3% |

The final A and B traces matched at each width. GPU clocks and desktop
load were uncontrolled. These short runs do not measure long-context
throughput. The CUDA test cuda_fp16_key_tiles_match_linear_layout compares
288 positions against the linear fallback used for capacities indivisible
by 32. Warp-parallel softmax changed greedy outputs and was reverted.

## Short and nearly full contexts

Run `make benchmark-contexts` to test 1, 64 and 256 streams in both
modes with Turbo and 2048 tokens per stream. For a single long run use
`make benchmark BENCH_ARGS="--turbo --batch-size 64 --full-context"`.

The short run starts immediately after the 20-token prompt. With
`--full-context`, each stream continues greedy decoding for 1939 untimed
steps, even after EOS. The 64 timed steps process context tokens 1960
through 2023 (one-based, including the prompt). Only timed predictions
appear in `--trace`. The timer starts at the same position for all streams,
including when a `--sync-every` chunk would cross that boundary.

Aggregate decode tokens/s on RTX 4060 Ti, one run per configuration,
default FP16 KV cache and `--sync-every 1`.

| Streams | Short | Nearly full |
|---:|---:|---:|
| 1 | 291.53 | 36.83 |
| 64 | 23124.76 | 2089.15 |
| 256 | 34170.74 | 3934.92 |

## Megakernel experiment

Run `make benchmark-contexts BENCH_ARGS="--turbo --megakernel"` for all
six cases. Run `cargo test --release megakernel_matches_staged_decode -- --ignored`
to compare predictions after prefill, slot reordering, multi-step decode
and slot reuse with both FP16 and INT8 KV caches.

Each token step launches one grid with one 256-thread CUDA block per
active stream. The block processes all 24 layers on one SM. CUDA schedules
the blocks and can assign a different SM on the next step. There is no
exclusive SM reservation. Prefill skips the output projection and argmax.
Decode reduces logits inside the block. Shared memory holds activations
and short attention scores. Above 256 positions the scores use global
scratch. Weights, KV cache, convolution history and Mamba state stay in VRAM.

With `--turbo`, both paths use INT8 Mamba state and parallel normalization.
The fused path skips graph replay and uses Q8 DP4A at every batch size.
The staged path uses DP4A at one stream and Tensor Cores at 64 and 256.
The comparison therefore includes changes to weight reuse and projection
throughput as well as launch overhead.

For the Turbo build on the RTX 4060 Ti, the CUDA driver reported 181
registers per thread, 38884 bytes of static shared memory per block and
zero bytes of local memory per thread. At 256 threads the occupancy API
reported a maximum of **one resident block per SM**.

Aggregate decode tokens/s on RTX 4060 Ti, 2048 positions, FP16 KV cache,
one run per configuration, 64 timed steps and default synchronization.
All 41088 timed token IDs matched across the six paired runs.

| Context | Streams | Turbo | Turbo + megakernel | Change |
|---|---:|---:|---:|---:|
| Short | 1 | 294.38 | 410.01 | +39.3% |
| Short | 64 | 23142.77 | 10041.83 | -56.6% |
| Short | 256 | 33938.77 | 10022.92 | -70.5% |
| Nearly full | 1 | 36.34 | 37.70 | +3.7% |
| Nearly full | 64 | 2084.28 | 1133.77 | -45.6% |
| Nearly full | 256 | 3764.64 | 1131.47 | -69.9% |
