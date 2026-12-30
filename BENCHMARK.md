# Falcon H1 Tiny 90M

Run `make build` for a release build or `make benchmark` to build, fetch
the model if missing and benchmark Turbo. Use `make download-model` for
the weights alone (requires wget). `make clean` keeps the model.
Override the benchmark options with e.g.
`make benchmark BENCH_ARGS="--turbo --batch-size 64 --context-length 8192"`.

Place the Q8_0 GGUF in `model/`. Build from the repository root.
CUDA requires the NVIDIA driver and clang++ with NVPTX support on PATH.
CPU inference needs neither.

CUDA needs compute capability 7.5 or newer; older GPUs are refused before
anything is compiled. The kernels are built for the newest target the GPU
supports. If clang++ does not know it, or the driver rejects the PTX, the
engine prints the reason, tries the next older target and prints the one it
ends up using. The oldest is sm_80 for the Tensor Core kernels, used from 16
slots on and with `--cuda-fp16` for any number of slots, and sm_75 otherwise.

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
each. At 2048 they need both `--turbo`, for its INT8 Mamba state, and
`--kv-cache-format int8`.

`--benchmark-position P` runs the 64 timed steps at positions P..P+63
instead of right after the prompt, to measure decode speed with a long
context (P + 64 must not exceed the context length). The skipped KV cache
positions are zero, so this measures speed, not generated text. The default
position has the same limit, so the benchmark needs 84 context tokens.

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

The server queues max(1024, slots) connections that wait to be accepted; the
kernel caps this at `net.core.somaxconn`. With the former queue of 128, a burst
of 256 clients could overflow it, and those clients retried after a second.

After a CUDA error while running, the engine is not used again: `/health` and
completion requests get status 503, and the server has to be restarted. A driver
call that hangs instead of failing is not detected. Rejected input does not stop
the engine. If a launch graph does not fit in GPU memory, the server prints that
once, keeps the graphs it has and runs new shapes without one.

`python tests/gpu_failure.py target/release/falconrs` checks this with a stand-in
for libcuda.so.1 whose downloads start to fail (it needs the GPU and gcc).

## RTX 5080 16 GB results

Ubuntu, driver 595.112, clang 21, `--turbo --benchmark`, medians of three runs.
Aggregate decode tokens/s; GPU clocks and temperature were uncontrolled.
Position 20 is right after the prompt; the others use `--benchmark-position`.
"Original" is commit 9c9750f, before the optimizations for this GPU, with only
`--benchmark-position` added; it accepted at most 256 slots.

| Slots | Context | Position | Original, FP16 KV | FP16 KV (default) | INT8 KV |
|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 20 | 142 | 2524 | 2502 |
| 1 | 2048 | 1960 | 26 | 2072 | 2219 |
| 64 | 8192 | 20 | 21842 | 82774 | 84664 |
| 64 | 8192 | 8000 | 507 | 7893 | 14254 |
| 256 | 2048 | 20 | 67067 | 137726 | 143285 |
| 256 | 2048 | 1960 | 7040 | 28360 | 49188 |
| 384 | 1024 | 20 | - | 146249 | 153963 |
| 256 | 8192 | 20 | - | does not fit | 142857 |
| 256 | 8192 | 8000 | - | does not fit | 14865 |

Throughput peaks near 384 slots and is about 7% lower at 1024.

`tests/stress.py` against `--turbo --server --context-length 1024` with as many
slots as requests, including prefill, HTTP and the Python client:

| Requests | Tokens each | Tokens/s |
|---:|---:|---:|
| 64 | 400 | 58818 |
| 256 | 32 | 47175 |
| 256 | 400 | 87285 |
| 512 | 400 | 87374 |
| 1024 | 400 | 90508 |

## INT8 KV cache

`--turbo --kv-cache-format int8` is the recommended option for long contexts and
for many slots. It is not the default because it changes some predictions.

Peak VRAM of the benchmark on the RTX 5080:

| Slots | Context | FP16 KV | INT8 KV |
|---:|---:|---:|---:|
| 256 | 2048 | 6996 MiB | 4020 MiB |
| 64 | 8192 | 6652 MiB | 3676 MiB |
| 256 | 8192 | does not fit | 13548 MiB |
| 1024 | 2048 | does not fit | 14812 MiB |

Quality was compared on 16 texts (8 prose, 8 code) of 8100 tokens with identical
input histories, INT8 KV against FP16 KV, both with `--turbo`:

| Positions | Same greedy choice | KL divergence | Perplexity FP16 | Perplexity INT8 |
|---|---:|---:|---:|---:|
| 0-511 | 94.9% | 0.0173 | 34.03 | 34.30 |
| 512-2047 | 94.9% | 0.0180 | 23.32 | 23.47 |
| 2048-4095 | 95.4% | 0.0173 | 21.65 | 21.64 |
| 4096-8099 | 95.2% | 0.0198 | 18.40 | 18.47 |
| all | 95.2% | 0.0187 | 20.85 | 20.92 |

The mean cosine similarity of the logits was 0.99994 (lowest 0.9963). The rise in
negative log-likelihood, 0.0034, is close to its standard error of 0.0029 between
texts. For scale, INT8 instead of FP16 projections changes 3.7% of the choices.
These are 16 texts and one small model; free-running generations do diverge, in
three trials after 2 to 37 tokens. Capacities below 16 slots use other kernels
and were not part of this comparison. The internal test `logit_quality` in
`src/cuda_tests.rs` repeats it on texts of your own.

## RTX 4060 Ti 16 GB results

These were measured with an earlier version of the kernels.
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
`--cuda-async` needs compute capability 8.0+ and at least 16 slots, and is an
error elsewhere, including one-shot prompts.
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

`python tests/targets.py` checks the fallback to older CUDA targets with a
stand-in for clang++ (it needs a GPU of compute capability 12.0).

## Experimental MXFP8 projections

The hidden flag `--cuda-mxfp8` runs the projections in e4m3 with power-of-two
block scales, on compute capability 12.0 only. It is faster with many slots but
clearly less accurate, so it is neither listed in `--help` nor recommended.
There is no fallback to another target. RTX 5080, FP16 KV, tokens/s:

| Slots | Position | INT8 (default) | MXFP8 |
|---:|---:|---:|---:|
| 1 | 20 | 2524 | 2191 |
| 64 | 20 | 82774 | 89482 |
| 256 | 20 | 137726 | 154896 |
| 256 | 1960 | 28360 | 28969 |
| 384 | 20 | 146249 | 163280 |

Against FP16 projections, MXFP8 kept 87.3% of the greedy choices with a KL
divergence of 0.112; the default INT8 projections kept 95.9% with 0.011.
`--cuda-mxfp8-int8 LIST` leaves chosen projections in INT8. LIST is separated by
commas: `proj` (Q, K, V and SSM input), `attn_out`, `ssm_out`, `up` (FFN up and
gate), `down` and `head`.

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
