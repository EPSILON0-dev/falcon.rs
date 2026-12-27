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
