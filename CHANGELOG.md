# Changelog

## [0.1.0] - 2026-06-03

### Added
- Project skeleton with Zig 0.16.0 build system
- GGUF v2/v3 parser with mmap-based loading
- Quantization support: Q2_K, Q4_K, Q8_K, IQ2_XXS
- DeepSeek V4 Flash model constants (43 layers, 256 experts, 4096-dim)
- Engine lifecycle: `engineOpen`, `engineClose`, `engineSummary`
- Session management with KV cache and token timeline
- CPU reference kernels (dense matmul, RMS norm, RoPE, attention, MoE)
- BPE tokenizer implementation
- Full inference graph: prefill + generation loop
- CLI with interactive and one-shot modes
- OpenAI-compatible HTTP server skeleton
- TileLang GPU kernel stubs
- Unit tests for gguf, quantize, model, and session modules
