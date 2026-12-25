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

## 2. Empirical Results (`google/gemma-4-E2B-it`, Single 16 GB RTX 5060 Ti)

Raw JSON: [`benchmarks/raw/benchmark_block_prefill_gemma4e2b.json`](../benchmarks/raw/benchmark_block_prefill_gemma4e2b.json)

- **5K Tokens (`4,585` tok / 19 blocks)**: `1_full_prefill` `3/3 (100%)`, `1.671 s`, `14.60 GB` VRAM vs **`4_mokv_block_only`** **`3/3 (100%)`**, `21.3` ptok (`-99.5%`), **`0.489 s` (`3.42×`)**, **`10.26 GB` VRAM**.
- **8K / 16K / 32K Scaling (`7,381` / `14,604` / `29,808` tok)**:
  - `1_full_prefill`: **OOM** at 8K, 16K, and 32K on 16 GB VRAM.
  - `2_specprefill_pruned_only`: `0/3` across all lengths (`11.04–11.06 GB` VRAM).
  - `3_specprefill_plus_mokv`: `1/3`–`2/3` (`11.06–11.08 GB` VRAM, `0.75–0.77 s`/q) — partially damped on synthetic repetitive logs by MoKV's Residual-Novelty Gate (`novelty_tau=0.35`).
  - **`4_mokv_block_only`**: **`3/3 (100%)` at every length (`12/12` total)** with strictly **flat `10.26 GB` VRAM** and **flat `0.448–0.453 s`/query**.

---

## 3. Limitations & Scope

Block-independent encoding trades cross-block prefill attention for $O(L)$ scaling and $O(1)$ peak VRAM. It excels at needle retrieval, long-document QA, codebase lookup, and SpecPrefill rescue; tasks requiring dense global aggregation across all blocks simultaneously (e.g., holistic document-wide theme synthesis) benefit from pairing with `specprefill_plus_mokv` or hierarchical summaries.
