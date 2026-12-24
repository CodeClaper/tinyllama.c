# tinyllama.c

<p align="center">
  <img src="docs/banner.svg" alt="tinyllama.c — pure C LLM inference, GGUF v3" width="686">
</p>

Tinyllama.c is a tiny and simple local inference engine for LLMs, written in pure C. It runs GGUF v3 model files (the format used by llama.cpp), loading them via mmap for zero-copy access. It provides four modes of operation:

- **server** — OpenAI-compatible HTTP chat server
- **chat** — Interactive CLI chat
- **bench** — CLI inference benchmark
- **test** — Deterministic inference test CLI with token/logit dumps

## Features

- Pure C, no external ML frameworks
- mmap-based zero-copy GGUF v3 model loading
- OpenAI-compatible chat completions API (`/v1/chat/completions`)
- OpenAI-style function calling: Qwen3.5 XML (`<tool_call><function=...>`), Qwen2 JSON, and Llama 3.x (`<|python_tag|>`) prompts, `tool_calls` responses, and tool-result history (the API client executes returned calls)
- Interactive CLI chat with conversation history
- Inference benchmark with time and throughput statistics
- Multi-threaded inference via thread pool
- Concurrent request slots (`-np`): each slot has a private session, KV cache, and activation arena, so requests no longer reset each other's state
- Micro-batching (`-ub`): prefill is split into bounded forward passes so activation memory scales with the micro-batch, not the context size
- Sampling controls: temperature, top-k, top-p, min-p, repeat penalty, frequency penalty, and presence penalty
- Thinking-mode toggle for reasoning models (`-nt` / `--no-thinking`)
- Supports multiple model architectures:
  - LLaMA
  - Qwen2
  - Qwen3 / Qwen3.5
  - Qwen4-Exp (hyper-connections, Gated DeltaNet / QSA hybrid attention, sparse MoE + shared expert, PLE n-gram embeddings)
  - Falcon-H1 (attention + Mamba2 hybrid)
  - Gemma 3
  - Inkling-2 / Inkling-2-Loop (short convolutions, relative attention, MoE, looped core)
  - DeepSeek (including MLA) — WIP
  - Falcon — WIP
- Multiple quantization formats (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, NVFP4, etc.)
- select-based event loop for HTTP serving (concurrent workers handle inference)
- Optional CUDA GPU acceleration with automatic CPU fallback (`GPU=1 make`)
- Optional Metal GPU acceleration on macOS with automatic CPU fallback (`METAL=1 make`)
- Partial GPU offload: `-ngl N` keeps the first `N` transformer layers on the GPU and the rest on the CPU, with only the hidden state crossing the bus at the split
- Graph workflow visualization: `--graph` prints every node (op, layer, backend, inputs, weights) before exiting
- CPU backends with x86 and ARM optimizations

## Supported Models

| Model Family | GGUF Architecture ID | Status |
|---|---|---|
| Qwen2 / Qwen2.5 | `qwen2` | Supported |
| Qwen3 / Qwen3.5 | `qwen35` | Supported |
| Qwen4-Exp | `qwen4exp` | Supported |
| LLaMA / Llama 2 / Llama 3 / Llama 3.1 / Llama 3.2 | `llama` | Supported |
| DeepSeek-V2 | `deepseek2` | WIP |
| Falcon | `falcon` | WIP |
| Falcon-H1 | `falcon-h1` | Supported |
| Gemma 3 | `gemma3` | Supported |
| Inkling-2 / Inkling-2-Loop | `inkling2` / `inkling2_loop` | Supported |

## Dependencies

- **Compiler:** GCC
- **Libraries:** libm (math), pthreads; eventfd on Linux (self-pipe on other platforms)
- **Optional:** CUDA toolkit (nvcc) for the GPU backend, or macOS with Xcode command line tools for the Metal backend
- **Optional tests:** Python 3 and pytest for the integration test suite
- **OS:** Linux and macOS (uses `mmap`; `select` for the event loop)

## Build

```bash
# Release build (O3, march=native, LTO) — produces server, chat, bench, and test
make

# Debug build (release flags + -g -DDEBUG; enables asserts, runs at near-release speed)
DEBUG=1 make

# Trace build (enables DBG_VEC tensor-print macro in model code)
DEBUG_VEC=1 make

# AddressSanitizer build (on top of release or DEBUG flags; ~2-4x slower, use for memory debugging)
SAN=1 make

# CUDA GPU build (requires nvcc; falls back to CPU per-op when the GPU path is unavailable)
GPU=1 make

# Metal GPU build (macOS only; requires clang + Metal framework)
METAL=1 make

# Run C unit tests and Python integration tests
make check

# Run Python integration tests (synthetic tiny GGUF fixtures; no model files needed)
make check-pytest

# Run real-model smoke tests against a local GGUF collection (skips unavailable architectures)
make check-models MODEL_ROOT=/path/to/models

# Run optional GPU synthetic tests (requires a GPU-enabled build/device)
make check-gpu

# Package the current git HEAD as a source tarball
make archive

# Clean
make clean
```

Binaries are produced at `src/server`, `src/chat`, `src/bench`, and `src/test`.

The pytest suite lives in `test/py/`. Synthetic architecture tests generate tiny GGUF v3 models on the fly, so contributors do not need large local checkpoints. Real-model smoke tests are opt-in via `MODEL_ROOT`; missing architectures are reported as skipped.

## Usage

### Server — OpenAI-compatible HTTP API

```bash
# Run with a GGUF model file
./src/server -m path/to/model.gguf

# Full options
./src/server -m model.gguf                    # Model file (required)
             --host 127.0.0.1                 # Host (default: 127.0.0.1; -h prints help)
             -p 8080                          # Port (default: 8080)
             -c 4096                          # Context size (default: auto, capped by VRAM)
             -ub 512                          # Max tokens per forward pass (default: 512)
             -n 393216                        # Max tokens (default: 393216)
             -t 0.8                           # Temperature (default: 0.8)
             -T 8                             # Total thread count (default: CPU cores)
             -np 2                            # Concurrent request slots (default: 1)
             -nt                              # Disable thinking mode
             -ngl -1                          # GPU layers (-1=auto, 0=CPU, default: -1)
             -tp 0.9                          # Top-p sampling (default: 0.9)
             -tk 40                           # Top-k sampling (default: 40)
             -P 0.05                          # Min-p threshold (default: 0.05)
             -rp 1.1                          # Repeat penalty (default: 1.1)
             -rl 64                           # Repeat penalty lookback (default: 64)
             -fp 0.0                          # Frequency penalty (default: 0.0)
             -pp 0.0                          # Presence penalty (default: 0.0)
             -i                               # Inspect model metadata only
             -g                               # Draw the graph workflow and exit

# Inspect a model without running the server
./src/server -m model.gguf -i

# Print the graph workflow (nodes, layers, backends, edges) and exit
./src/server -m model.gguf -ngl 12 --graph
```

Send requests to the server:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
  "model": "qwen2.5",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ]
}'
```

Function tools can be supplied through the OpenAI `tools` and `tool_choice`
fields. Tool support is selected by the model architecture:

- **Qwen3.5 / Qwen4-Exp** uses the XML form from its GGUF chat template:
  `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`.
- **Qwen2** uses `<tool_call>{"name":...,"arguments":{...}}</tool_call>`
  (Hermes-style `to=name` calls are also accepted).
- **Llama 3.x** uses `<|python_tag|>{"name":...,"parameters":...}` calls.

Calls are returned with `finish_reason: "tool_calls"`. The caller executes the
function and sends its result back in a subsequent `role: "tool"` message;
Qwen tool results are rendered back as `<tool_response>` turns, matching each
model's template. Architectures without a registered tool protocol (currently
Gemma 3, DeepSeek, Falcon, Falcon-H1) reject tool requests with HTTP 400. The
server never executes commands or other functions from HTTP requests.

### Concurrent requests (`-np` / `--parallel`)

`-np N` (default `1`) creates `N` request slots. The event loop accepts connections and reads requests, then hands each one to a worker bound to a private `Session`, so up to `N` generations run at once and additional requests wait in a bounded queue.

- Every slot owns its own KV cache, activation arena, token/logits buffers, and recurrent state (e.g. Qwen3.5 SSM state); requests on different slots never share mutable inference state.
- Model weights are loaded once and shared: the mmap-backed CPU weights are read-only for all slots, and the CUDA/Metal weight cache is global and de-duplicated.
- Memory therefore grows as `weights + N × (arena + KV cache + recurrent state)`. Since each slot uses the full `-c` context size, raise `-np` with that in mind.
- `-T` is the total worker-thread budget and is split evenly across slots (`max(1, -T / -np)`).
- CPU slots run forward passes concurrently. CUDA/Metal share process-global scratch buffers, so forward passes from different slots are serialised (the server logs a warning); concurrent HTTP handling still works, but GPU compute is one slot at a time.

For example, four simultaneous requests with two slots complete as two pairs, each pair reusing its slot's pre-allocated session:

```bash
./src/server -m model.gguf -np 2 -T 8 -c 4096
```

### Chat — Interactive CLI

```bash
# Start an interactive chat session
./src/chat -m path/to/model.gguf

# Full options
./src/chat -m model.gguf                      # Model file (required)
           -c 4096                            # Context size (default: auto, capped by VRAM)
           -ub 512                            # Max tokens per forward pass (default: 512)
           -n 393216                          # Max tokens per response (default: 393216)
           -T 8                               # Thread count (default: CPU cores)
           -nt                                # Disable thinking mode
           -ngl -1                            # GPU layers (-1=auto, 0=CPU)
           -t 0.8                             # Temperature (default: 0.8)
           -tp 0.9                            # Top-p sampling (default: 0.9)
           -tk 40                             # Top-k sampling (default: 40)
           -P 0.05                            # Min-p threshold (default: 0.05)
           -rp 1.1                            # Repeat penalty (default: 1.1)
           -rl 64                             # Repeat penalty lookback (default: 64)
           -fp 0.0                            # Frequency penalty (default: 0.0)
           -pp 0.0                            # Presence penalty (default: 0.0)
           -s "You are a helpful assistant."  # System prompt
           -i "Who is Isaac Newton?"          # Direct input (one-shot, non-interactive)

# With a custom system prompt
./src/chat -m model.gguf -s "You are a Python programming expert."

# One-shot: answer a single prompt and exit
./src/chat -m model.gguf -i "Who is Isaac Newton?"
```

During the chat session, use `/clear` to reset the conversation and `/quit` to exit.
Passing `-i` / `--input` skips the interactive loop, prints only the generated
reply, and exits.

### Bench — Inference Benchmark

```bash
# Run a benchmark with a prompt
./src/bench -m path/to/model.gguf -i "Who is Isaac Newton?"

# Full options
./src/bench -m model.gguf                     # Model file (required)
            -c 4096                           # Context size (default: auto, capped by VRAM)
            -ub 512                           # Max tokens per forward pass (default: 512)
            -n 128                            # Tokens to generate per iteration (default: 128)
            -T 8                              # Thread count (default: CPU cores)
            -ngl -1                           # GPU layers (-1=auto, 0=CPU)
            -t 0.8                            # Temperature (default: 0.8)
            -tp 0.9                           # Top-p sampling (default: 0.9)
            -tk 40                            # Top-k sampling (default: 40)
            -P 0.05                           # Min-p threshold (default: 0.05)
            -i "Some prompt"                  # Input prompt (required)
            -r 5                              # Repeat count (default: 1)
            -o output.txt                     # Save generated text to file

# Run 10 iterations and save output
./src/bench -m model.gguf -i "Explain quantum computing." -r 10 -o output.txt
```

The benchmark runs the prompt through prefill and generation phases, repeating `-r` times, then prints timing statistics including average tokens/second for both phases and peak memory usage. A GPU build prints the active device (`CUDA`, `Metal`, or `CPU`).

### Test — deterministic inference and token/logit dumps

`src/test` runs greedy inference without sampling noise and emits machine-readable token and logit data for golden/regression checks and reference comparisons.

```bash
# Generate deterministic tokens and inspect the prompt-position logits
./src/test -m model.gguf -ngl 0 -c 256 -ub 16 -n 4 \
  -i "Hello" --dump-tokens --dump-logits --logits-top 10 --dump-text
```

Options:

```text
-m  | --model           <path>    Model GGUF path (required)
-i  | --input           <text>    Prompt passed through the model's chat template
    | --ids             <list>    Exact prompt token IDs, comma/space separated
-s  | --system          <text>    Optional system prompt
-c  | --ctx             <int>     Context size (default: auto)
-ub | --ubatch          <int>     Max tokens per forward pass (default: 512)
-n  | --tokens          <int>     Greedy tokens to generate (default: 16)
-T  | --threads         <int>     Thread count (default: CPU cores)
-ngl| --n-gpu-layers    <int>     GPU layers (-1=auto, 0=CPU)
-nt | --no-thinking               Disable thinking prompt block
    | --ignore-eos                Do not stop generation at EOS
    | --dump-tokens               Print prompt/generated token IDs
    | --dump-logits               Print top logits from the final prompt position
    | --logits-top      <int>     Number of logits to print (default: 10, 0=all)
    | --dump-text                 Print decoded generated text
```

Output format:

```text
prompt_tokens: 1 2 3
logit 0 1234 12.345
logit 1 5678 10.222
generated_tokens: 1234 5678
text: ...
```

`--dump-tokens` and `--dump-logits` are stable enough for golden files; `--ids` allows exact token-sequence comparisons against reference implementations.

### Partial GPU offload (`-ngl`)

`-ngl N` places the first `N` transformer layers on the GPU and runs the rest on the CPU, so a model whose weights exceed VRAM can still use the card. The default `-ngl -1` auto-fits `N` from the free device memory; `-ngl 0` forces CPU-only; `N >= n_layer` runs the whole model on the device. Weights of CPU layers stay in the mmap'd file, and only the hidden state at the split layer crosses the bus once per forward pass (`OP_D2H`), with the reverse copy (`OP_H2D`) when a later layer returns to the device. Each backend has its own activation arena and KV cache, and the runtime rejects a split that does not fit rather than silently falling back.

Use `--graph` to inspect the resolved split — every node's `bkd` column shows `cpu`/`cuda`/`metal` and the `h2d`/`d2h` nodes mark the boundaries:

```bash
./src/server -m model.gguf -ngl 12 --graph
```

For example, a 27B Q4 model on an 8 GB card keeps roughly 25 of 65 layers on the GPU.

## Benchmark

Benchmark results on a consumer desktop (12 threads, context 4096, 128 generated tokens). Offloading matmuls to the GPU speeds up generation by roughly 6-14x over CPU-only:

| Model | Device | Quant | Peak Mem | TTFT | Prefill | Generate | tok/s |
|---|---|---|---|---|---|---|---|
| Qwen2.5 1.5B Instruct | CPU | Q4_K_M | 1198 MB | 341.0 ms | 341.0 ms (38.1 tok/s) | 11386.6 ms | 11.2 |
| Qwen2.5 1.5B Instruct | CUDA | Q4_K_M | 1403 MB | 480.8 ms | 480.8 ms (27.0 tok/s) | 1739.0 ms | 73.6 |
| Qwen2.5 1.5B Instruct | CPU | Q3_K_M | 1043 MB | 427.9 ms | 427.9 ms (30.4 tok/s) | 10054.4 ms | 9.8 |
| Qwen2.5 1.5B Instruct | CUDA | Q3_K_M | 1249 MB | 374.7 ms | 374.7 ms (34.7 tok/s) | 1772.0 ms | 72.2 |
| Qwen3.5 0.8B | CPU | BF16 | 3013 MB | 609.9 ms | 609.9 ms (57.4 tok/s) | 23790.0 ms | 5.4 |
| Qwen3.5 0.8B | CUDA | BF16 | 2017 MB | 522.1 ms | 522.1 ms (67.0 tok/s) | 1482.0 ms | 86.4 |
| Gemma 3 1B Instruct | CPU | F16 | 2597 MB | 540.6 ms | 540.6 ms (66.6 tok/s) | 30472.3 ms | 4.2 |
| Gemma 3 1B Instruct | CUDA | F16 | 2290 MB | 696.6 ms | 696.6 ms (51.7 tok/s) | 2367.7 ms | 54.1 |

> CUDA row built with `GPU=1 make`; matmuls above a size threshold run on the GPU, smaller ones fall back to CPU. The GPU path trades slower prefill on the small prompt (fixed kernel-launch overhead per op) for a large generation throughput win.

## Project Structure

```
- src/
  - server.c          — CLI entry point, HTTP server, request worker pool, option parsing
  - chat.c            — Interactive CLI chat
  - bench.c           — Inference benchmark
  - test.c            — Deterministic inference/test CLI (token/logit dumps)
  - core.c / core.h   — Engine/model loading, GGUF parsing
  - graph.c / graph.h — Forward-pass graph construction, scheduling, visualization
  - mm.c              — Safe memory allocators
  - mm.h
  - asctx.c / asctx.h — Activation arena (scratch allocator)
  - slog.c            — Logging
  - slog.h
  - utils.c           — String parsing, key comparison, etc.
  - utils.h
  - el.c              — select-based event loop
  - el.h
  - anet.c            — TCP networking helpers
  - anet.h
  - http.c            — HTTP request/response helpers
  - http.h
  - tokenizer.c       — Tokenizer (BPE/SPM/WPM)
  - tokenizer.h
  - tool.c            — Per-architecture function-call parsing/formatting
  - tool.h
  - sampler.c         — Token sampling
  - sampler.h
  - pthreads.c        — Thread pool
  - pthreads.h
  - quants.c          — Quantized tensor dequantization
  - quants.h
  - kvcache.c         — KV cache
  - kvcache.h
  - rax.c             — Radix tree
  - rax.h
  - linenoise.c       — Line editing for the interactive chat
  - linenoise.h
  - banner.h          — 3D startup banner
  - model/            — Architecture-specific forward passes
    - model.h
    - llama.c         — LLaMA architecture
    - qwen25.c        — Qwen2.5 architecture
    - qwen35.c        — Qwen3.5 architecture
    - qwen4exp.c      — Qwen4-Exp architecture (HC, Gated DeltaNet, QSA, PLE, MoE)
    - deepseek.c      — DeepSeek architecture (WIP)
    - falcon.c        — Falcon architecture (WIP)
    - falcon_h1.c     — Falcon-H1 architecture (attention + Mamba2)
    - gemma3.c        — Gemma 3 architecture
    - inkling2.c      — Inkling-2 / Inkling-2-Loop architecture
  - backend/          — Hardware backends
    - cpu/            — CPU-optimized kernels
      - cpu.c         — Kernel dispatcher
      - cpu.h
      - cpu_x86.c     — x86 SIMD optimizations
      - cpu_arm.c     — ARM NEON optimizations
      - cpu_op.c      — CPU ops that bridge the graph to kernels
      - cpu_op.h
    - gpu/            — GPU-optimized kernels
      - gpu.cu        — CUDA persistent-weight dequant + matmul/matvec backend
      - gpu.h
      - gpu_op.cu     — CUDA graph ops
      - gpu_op.h
    - metal/          — Metal GPU backend (macOS only)
      - metal.m       — Objective-C host side
      - metal.h
      - metal_internal.h
      - metal_op.m    — Metal graph ops
      - metal_op.h
      - metal.metal   — MSL kernels (embedded via generated metal_msl.h)

- test/               — Unit tests
  - Makefile
  - c/                — Test sources
    - minunit.h
    - test_pthreads.c — Thread pool tests
    - test_qwen25.c   — Qwen2 integration tests
    - test_qwen35.c   — Qwen3.5 integration tests
    - test_utils.c    — Utility function tests
    - test_gpu.c      — GPU backend tests (`GPU=1 make check`)
    - test_metal.c    — Metal backend tests (`METAL=1 make check`)
  - py/               — Python/pytest integration tests
    - conftest.py          — Shared binaries fixture for pytest
    - gguf_tiny.py         — Stdlib-only GGUF v3 writer and tiny synthetic model fixtures
    - model_test_utils.py  — Shared smoke, GPU, and real-model test helpers
    - logits_test_utils.py — Shared logits dump, comparison, and CPU/GPU helpers
    - test_cli.py          — `src/test` dump and unknown-architecture tests
    - test_<arch>.py       — Per-architecture smoke, logits, real-model, and GPU tests
    - generate_test_vectors.py
```
