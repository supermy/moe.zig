# moe.zig

DeepSeek V4 Flash inference engine, rewritten in Zig with TileLang GPU kernels.

A Zig port of [ds4.c](https://github.com/drawlinson/ds4) — minimal, readable, and fast.

## Status

Work in progress. Core infrastructure complete:

- [x] GGUF model loader (mmap-based, v2/v3)
- [x] Quantization formats (Q2_K, Q4_K, Q8_K, IQ2_XXS)
- [x] CPU reference kernels
- [x] BPE Tokenizer
- [x] Full inference graph (43 layers, MoE, compressed KV cache)
- [x] CLI interactive mode
- [x] OpenAI-compatible HTTP server
- [x] TileLang GPU kernel stubs

## Build

Requires Zig 0.16.0+

```bash
zig build
```

## CLI Usage

```bash
# One-shot generation
./zig-out/bin/moe -m model.gguf -p "Explain quantum computing"

# Interactive mode
./zig-out/bin/moe -m model.gguf

# CPU backend
./zig-out/bin/moe -m model.gguf --cpu -p "Hello"
```

## Server Usage

```bash
./zig-out/bin/moe-server -m model.gguf --port 8000
```

API is compatible with OpenAI `/v1/chat/completions`.

## Architecture

```
src/
  engine.zig      -- Public API: engineOpen, engineClose, eval, sample
  gguf.zig        -- GGUF parser and mmap loader
  quantize.zig    -- Quantization block layouts and dequant tables
  tensor.zig      -- Tensor views and scratch buffers
  model.zig       -- DeepSeek V4 Flash fixed shape constants
  session.zig     -- KV cache, token timeline, sampling
  tokenizer.zig   -- BPE tokenizer (from vocab.json)
  cpu_kernels.zig -- CPU reference implementations
  attention.zig   -- Flash Attention / standard attention
  moe.zig         -- Mixture of Experts routing and FFN
  main.zig        -- CLI entry point
  server.zig      -- HTTP server

tilelang/
  (GPU kernel directory)
```

## License

MIT
