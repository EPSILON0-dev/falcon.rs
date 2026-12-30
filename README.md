# falcon.rs

A Rust inference engine for **Falcon-H1-Tiny-90M-Instruct**. It runs the Q8_0 GGUF on NVIDIA GPUs with custom CUDA kernels or on a CPU with a Rust reference implementation.

On an RTX 5080 16 GB, the engine decodes **~138,000 aggregate tokens/s** across 256 concurrent sequences on a short prompt, about **540 tokens/s per sequence**. A single sequence runs at ~2,500 tokens/s. On the same short-prompt workload, the RTX 4060 Ti 16 GB reached **48,520 aggregate tokens/s** with INT8 KV. With FP16 KV it reached **45,192**, up **42%** from the [earlier Turbo median of 31,807](BENCHMARK.md#rtx-4060-ti-16-gb-results). [See the benchmark setup and trade-offs](BENCHMARK.md).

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

The download target fetches the [Q8_0 weights from TII](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct-GGUF) into `model/`. Keep a single GGUF there. The loader expects this specific architecture and tensor layout. It rejects a file whose tensors are missing, duplicated, of the wrong type or shape or not finite, or whose vocabulary does not fit the tokenizer, and says what is wrong.

The engine selects CUDA when available and otherwise uses CPU. Use `--runtime cpu` or `--runtime cuda` to choose explicitly. CUDA needs compute capability 7.5 (Turing) or newer. INT8 Tensor Core projections are used on 8.0+ for capacities of at least 16 slots. If `clang++` or the driver does not support the GPU's own target, the engine tries older ones and prints which one it uses.

### Select a GPU series

`--gpu-series 40xx` selects the first visible CUDA device with compute capability 8.9 (Ada). Use `--gpu-series 50xx` for 12.0 (Blackwell). This checks compute capability, so compatible non-GeForce cards also match. Combine it with `--device N` to require a specific index to match. A mismatch stops the run. Omit the flag for automatic selection.

```sh
./target/release/falconrs --gpu-series 40xx --turbo --server
./target/release/falconrs --gpu-series 50xx --turbo --server
```

## Serve requests

```sh
./target/release/falconrs --turbo --server
```

Turbo enables parallel normalization, INT8 recurrent state and CUDA Graphs with overlapping attention and Mamba branches. It defaults to 256 slots with 2,048 tokens each and takes up to 1,024. For longer conversations, trade concurrency for context:

```sh
./target/release/falconrs --turbo --server --batch-size 64 --context-length 8192
./target/release/falconrs --turbo --server --batch-size 1024 --context-length 1024
```

Each slot's budget includes the prompt and generated tokens. Both limits affect VRAM use. Turbo needs about 12 KiB (FP16 KV) or 6.2 KiB (INT8 KV) per slot and context position, plus 2 MiB per slot. INT8 recurrent state can change predictions independently of the KV cache format.

### KV cache precision

Turbo defaults to **INT8 KV on Ada GPUs with up to 34 SMs**, including the RTX 4060 Ti. This applies with or without `--gpu-series`. Other CUDA configurations default to FP16. The startup log shows the selected format. To keep the previous behavior on a 4060 Ti, pass `--kv-cache-format fp16`.

```sh
./target/release/falconrs --turbo --server --kv-cache-format int8
./target/release/falconrs --turbo --server --kv-cache-format int8 --context-length 8192
```

`--kv-cache-format int8` cuts the KV cache to about 6.2 KiB per slot and position. On the RTX 5080, decoding with a nearly full context is 1.7–1.8 times faster with many slots, and 256 slots of 8,192 tokens fit in 16 GB. It changes some predictions: over 129,600 positions of long texts, 95.2% of the greedy choices matched the FP16 cache and perplexity rose by about 0.3%, with no loss that grows with the position. [Speed and quality measurements](BENCHMARK.md#int8-kv-cache).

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

If the GPU fails, the server stays up but answers `/health` and all completion requests with status 503 until it is restarted. Streams that were running end with an `{"error": ...}` event.

## Reproduce the measurements

```sh
make benchmark
make benchmark BENCH_ARGS="--turbo --batch-size 64 --context-length 8192"
```

The decode benchmark warms up the engine, processes a 20-token prompt and times 64 generation steps per slot, continuing past EOS. It reports time to first token separately. A configured 8K context still uses the same short prompt.

### RTX 4060 Ti 16 GB

Median aggregate decode tokens/s over three Turbo runs per configuration

| Streams | Decode positions | FP16 KV | INT8 KV (default) | Gain |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 20–83 | 45,192 | 48,520 | 7.4% |
| 128 | 1,984–2,047 | 8,126 | 12,339 | 51.8% |

```sh
make benchmark BENCH_ARGS="--gpu-series 40xx --turbo"
make benchmark BENCH_ARGS="--gpu-series 40xx --turbo --batch-size 128 --benchmark-position 1984"
```

Add `--kv-cache-format fp16` inside `BENCH_ARGS` to reproduce the FP16 column. The second command jumps to a high position after the short prompt to measure attention cost. On Ada GPUs with up to 34 streaming multiprocessors, the engine now skips split-K attention for FP16 caches at 128 or more active rows. This avoids writing and merging partial results. At 128 streams the median rose from 7,850 to 8,126 tokens/s (+3.5%) versus `df5c3a8`. All six token traces matched. The short-prompt workload already used a single attention pass.

### Experimental INT4 Mamba state

Turbo keeps the Mamba state in INT8 by default. To try INT4 independently of KV precision, run

```sh
make benchmark BENCH_ARGS="--gpu-series 40xx --turbo --kv-cache-format int8 --cuda-i4-state"
```

INT4 packs 64 values per channel into 32 bytes and stores four FP32 scales, one per group of 16. At 256 slots this reduces recurrent state across 24 layers from 306 to 216 MiB. On the RTX 4060 Ti, median short-prompt throughput over three runs went from 48,617 to 54,566 tokens/s (+12.2%) with INT8 KV in both runs.

**Quality drops.** On 16 sequences of 2,048 tokens from this repository's documentation and source code, both configurations received the same input at every step. INT4 agreed with INT8 on 82.35% of greedy choices. Next-token perplexity rose from 26.35 to 28.04 (+6.4%). This test does not measure chat quality. Leave the flag off for normal use.

### Server throughput

To include prompt processing, streaming and HTTP overhead, start the Turbo server and run:

```sh
python3 tests/stress.py 8080 256 32
```

That workload measured **~47,000 aggregate tokens/s** on the RTX 5080, where the Python client is a large part of the time. Results depend on prompt length, concurrency, GPU clocks and client overhead.

Run `./target/release/falconrs --help` for the user options; hidden experimental flags are described in [BENCHMARK.md](BENCHMARK.md). Use `cargo test --release` for unit tests. BENCHMARK.md also covers GPU checks and precision comparisons.
