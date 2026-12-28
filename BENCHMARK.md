# Falcon H1 Tiny CPU benchmark

The Ryzen 7 8845HS run used PoCL 7.2, eight CPU workers and one logical CPU per physical core. The CPU IDs below are specific to this machine. Check the selected OpenCL device and the VNNI startup message. The engine prefers a GPU when available. The --cpu flag selects the Rust reference engine and bypasses OpenCL.

With a registered PoCL ICD and the Q8_0 GGUF in model/, run

```sh
export POCL_MAX_PTHREAD_COUNT=8
taskset -c 0,2,4,6,8,10,12,14 cargo test --release --features context-2k stress_decode -- --ignored --nocapture
taskset -c 0,2,4,6,8,10,12,14 cargo run --release --features context-2k -- --server
```

In another terminal run

```sh
python tests/stress.py 8080 64 32
python -B tests/batch.py 8080
```

The raw benchmark warms up each batch size and measures 64 decode steps after a 20-token prompt. It feeds back sampled tokens even after EOS for a fixed workload. The HTTP test measures 64 simultaneous requests, including prefill and transport. Neither test fills the 2,048-token context.

On x86-64 PoCL CPUs with AVX-512 VNNI, the optimized path uses unsigned packed weights with signed activation correction, FP16 recurrent storage and FP32 state updates. Changes in rounding and reduction order can change generated text. Set FALCON_PORTABLE=1 to compare the portable OpenCL path with FP32 recurrent storage.

## Single-launch experiment

Set `FALCON_SINGLE_KERNEL=1` on a PoCL CPU with AVX-512 VNNI to run one OpenCL kernel per batch step. Each work item owns up to eight streams for all 24 layers. One full batch creates eight independent work items. Small batches can underutilize the CPU, so the staged path remains the default. Unset the variable to switch back.

```sh
export POCL_MAX_PTHREAD_COUNT=8
export FALCON_SINGLE_KERNEL=1
taskset -c 0,2,4,6,8,10,12,14 cargo test --release --features context-2k stress_decode -- --ignored --nocapture
taskset -c 0,2,4,6,8,10,12,14 cargo run --release --features context-2k -- --server
```

The single-launch path allocates each KV array as one contiguous buffer spanning all layers. Each array needs 768 MiB at 2K or 3 GiB at 8K with 64 slots. The OpenCL device must allow individual allocations of that size.

Run `cargo test --release --features context-2k token_step_matches_staged -- --ignored` to compare token IDs for both paths, including a partial batch with reused slots.

For Rust profile-guided optimization, run `taskset -c 0,2,4,6,8,10,12,14 scripts/pgo.sh` with a matching LLVM version of `llvm-profdata`. This trains on the decode benchmark and prints the server binary path. PoCL compiles the OpenCL kernels separately at runtime.

## Runtime selection

Run `target/release/falconrs --help` for all options. Device indices are local
to each runtime. With no runtime specified, Falcon prefers an OpenCL GPU,
then another OpenCL device, then Rust CPU. An explicit CL request never
falls back to Rust. CUDA is reserved for future support.

```sh
target/release/falconrs --device-list
target/release/falconrs --runtime cpu --kv-cache-format fp16 "Hello"
RUSTICL_ENABLE=radeonsi target/release/falconrs --runtime cl --device 0 --server \
  --server-ip 127.0.0.1 --server-port 8080 --context-length 2048 \
  --batch-size 8 --kv-cache-format int8
```

Use the same Rusticl environment when listing devices if needed. Binding
to 0.0.0.0 exposes the unauthenticated API on all IPv4 interfaces.
Batch size sets the server slot limit (1–64); one-shot prompts use one slot.
Context length (1–8192) includes input and output and overrides the build
default. CPU keeps FP32 by default, CL uses FP16. INT8 stores each 64-element
key (after rotation) and value with its own FP16 scale. Attention still
computes in FP32. Token choices can change with cache format.

## Comparing OpenCL devices and KV formats

Use the device index reported by `--device-list` in the same environment.
For example, to measure 64 streams on device 0 with INT8 KV:

```sh
FALCON_BENCH_ARGS="--device 0 --batch-size 64 --kv-cache-format int8" \
  POCL_MAX_PTHREAD_COUNT=8 taskset -c 0,2,4,6,8,10,12,14 \
  cargo test --release --features context-2k stress_decode -- --ignored --nocapture
```

Repeat with `fp16` and with `--batch-size 1`. The test selects CL explicitly;
check the printed device name. Set `TRACE` to an output path only if you
want to save the generated token IDs. The reported first-token time includes
the prompt pass but excludes model loading and the warm-up step.

### Ryzen 7 8845HS vs Radeon 780M baseline

Two passes, second in reverse order. Staged kernels, 2K capacity, 20 prompt
tokens and 64 decode steps per stream. Decode rates are aggregate tokens/s;
TTFT is mean time to first token in milliseconds. Both used OpenCL.

| Device | KV | Streams | Pass 1 | Pass 2 | Mean TTFT |
|---|---|---:|---:|---:|---:|
| Ryzen, PoCL 7.2 VNNI | FP16 | 1 | 197.87 | 180.17 | 94 |
| Ryzen, PoCL 7.2 VNNI | INT8 | 1 | 204.83 | 194.53 | 94 |
| Radeon, Rusticl | FP16 | 1 | 19.71 | 21.42 | 790 |
| Radeon, Rusticl | INT8 | 1 | 18.70 | 20.23 | 789 |
| Ryzen, PoCL 7.2 VNNI | FP16 | 64 | 3622.14 | 3335.21 | 344 |
| Ryzen, PoCL 7.2 VNNI | INT8 | 64 | 3918.00 | 3318.63 | 321 |
| Radeon, Rusticl | FP16 | 64 | 107.36 | 109.05 | 8134 |
| Radeon, Rusticl | INT8 | 64 | 108.31 | 108.92 | 7615 |

Clocks and temperature were not controlled. The CPU used eight workers.
The Radeon used portable kernels; this compares implementations, not peak
hardware performance. The short prompt does not exercise a full KV cache.
