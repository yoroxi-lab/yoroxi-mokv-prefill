# O(L) Block Prefill & SpecPrefill + MoKV Safety Net: Breaking the Quadratic Prefill Wall on Single Consumer GPUs

**Author**: yoroxi-lab & Isao Shibuya  
**Date**: December 2026  
**Companion Core Paper**: MoKV ([DOI 10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974))

---

## Abstract

Standard Transformer prefill scales quadratically ($O(L^2)$) in attention compute and activation memory, causing out-of-memory (OOM) failures even at 8K–32K tokens on 16 GB consumer GPUs. Pruning-based prefill accelerators (e.g., SpecPrefill / head+tail retention) reduce prefill cost to $O(1)$ but permanently lose facts located in evicted middle blocks (`0/3` recall). We show that encoding long documents into fixed-size (`256`-token) quantized `.mokv` KV-cache experts transforms prefill into strictly linear $O(L)$ compute with **flat $O(1)$ peak VRAM (`10.26 GB`)**, achieving `12/12 (100%)` middle-block needle recall across 5K–32K tokens with **`3.42×` faster query wall time** at 5K (`1.671 s → 0.489 s`) and zero training.

---

## 1. Architecture

1. **O(L) Block-Only Prefill (`mokv_block_only`)**:
   - Split a long document of length $L$ into $M = \lceil L / B \rceil$ fixed blocks of size $B = 256$ tokens (staying strictly below hybrid sliding-window limits such as Gemma-4's `512`).
   - Encode each block independently into an `int4` `.mokv` expert on disk. Total encode compute is $O(M \cdot B^2) = O(L \cdot B) = O(L)$ with **constant peak VRAM** regardless of $L$.
   - At query time, only the short question (`~24` tokens) is prefilled; MoKV dynamically mounts the relevant `.mokv` block(s) during decode with exact orthogonal RoPE alignment.
2. **SpecPrefill + MoKV Safety Net (`specprefill_plus_mokv`)**:
   - Retain global document framing (head + tail blocks, `~857` tokens) in the prompt for coherent summarization/formatting while storing all pruned middle blocks in `.mokv`.
   - Whenever decode requires a detail from an evicted middle block, MoKV mounts it on demand, recovering `0/3 → 3/3 (100%)` recall at flat `~11.0 GB` VRAM.

---

## 2. Empirical Results (Single Idle 16 GB RTX 5060 Ti)

### 2.1 Multi-Model $O(L)$ Block Prefill (5K / 8K / 16K / 32K)
Raw JSONs: [`benchmark_block_prefill_gemma4e2b.json`](../benchmarks/raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](../benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json)

- **`google/gemma-4-E2B-it` (2B Hybrid)**: `1_full_prefill` OOMs at 8K/16K/32K (`1.671 s`, `14.60 GB` at 5K), whereas **`4_mokv_block_only`** achieves **`12/12 (100%)`** across 5K–32K at flat **`10.26 GB` VRAM** and **`0.45–0.49 s`/query** (`3.42×` faster at 5K).
- **`Qwen/Qwen3-0.6B` (0.6B Dense, `--no-think`)**: `1_full_prefill` scales `4.09 GB → 5.95 GB → 10.61 GB → OOM` at 32K; `2_specprefill_pruned_only` scores `0/12 (0%)`; **both `3_specprefill_plus_mokv` (`1.95–1.98 GB`, `0.50–0.53 s`) and `4_mokv_block_only` (`1.27 GB` flat = `8.35×` less VRAM at 16K, `0.40–0.43 s` = `3.82×` faster) achieve `12/12 (100%)`**!

### 2.2 Cross-Size 2-Model SpecPrefill + MoKV Safety Net (16K Doc / 64 Blocks, Native C++ `mokv-llama`)
Raw JSONs: [`benchmark_cross_gemma4_4b_x_26b.json`](../benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](../benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json)

- **`Gemma-4-E4B` (4B Draft, `6.56 s` C++) / `Gemma-4-E2B` (2B Draft, `6.02 s` PyTorch) × `Gemma-4-26B-A4B` (26B MoE Target, `UD-IQ4_NL`)**: `1_draft_pruned_only` scores `0/3 (0%)` (`3.609 s`); **`2_draft_plus_mokv_net` recovers `3/3 (100%)`** (`3.116 s`) regardless of whether a 2B or 4B draft pruner is used (because the MoKV safety net rescues any draft pruning miss); **`3_mokv_block_only_0_ctx` achieves `3/3 (100%)` at `22.3` prompt tok (`-98.7%`), `16.6 tok/s`, and `0.843 s`/query (`4.28×` faster)**!
- **`Qwen3-0.6B` (0.6B Draft, `3.48 s`) × `Qwen3-Swallow-30B-A3B` (30B MoE Target, `IQ4_XS`)**: `1_draft_pruned_only` scores `0/3 (0%)` (`6.119 s`, `4.0 tok/s`); `2_draft_plus_mokv_net` recovers `1/3`; **`3_mokv_block_only_0_ctx` achieves `2/3` at `23.3` prompt tok (`-98.7%`), `19.6 tok/s` (`4.9×` faster decode), and `1.287 s`/query (`4.75×` faster wall)**!

---

## 3. Limitations & Scope

Block-independent encoding trades cross-block prefill attention for $O(L)$ scaling and $O(1)$ peak VRAM. It excels at needle retrieval, long-document QA, codebase lookup, and SpecPrefill rescue; tasks requiring dense global aggregation across all blocks simultaneously (e.g., holistic document-wide theme synthesis) benefit from pairing with `specprefill_plus_mokv` or hierarchical summaries.
