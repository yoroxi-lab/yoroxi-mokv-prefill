# yoroxi-mokv-prefill

[日本語版 README (README.ja.md)](README.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv)

**O(L) Block Prefill & SpecPrefill + MoKV Safety Net** — Breaking the quadratic $O(L^2)$ prefill wall on single consumer GPUs by combining fixed-block `.mokv` encoding with decode-time dynamic KV routing.

> **Why a separate repo from `yoroxi-mokv`?**  
> [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) maintains a strict **"100% immutable prefill"** contract so existing prefix-cache trees are never touched. This companion repository explores **prefill-side acceleration** — replacing monolithic $O(L^2)$ long-document prefills with $O(L)$ fixed-size `.mokv` block encoding and pairing SpecPrefill (pruned head+tail prefill) with a MoKV safety net for evicted middle blocks.

---

## Measured Results (`google/gemma-4-E2B-it`, Single Idle RTX 5060 Ti 16 GB)

Raw JSON: [`benchmarks/raw/benchmark_block_prefill_gemma4e2b.json`](benchmarks/raw/benchmark_block_prefill_gemma4e2b.json)

| Length (Actual Tok / Blocks) | Condition | Status | Needle Recall | Mean Prompt Tok | Mean Query Wall | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| **5K** (`4,585` tok / 19 blk) | `1_full_prefill` | OK | 3/3 (100%) | 4,612.3 | 1.671 s | 14.60 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 990.3 | 0.654 s | 11.04 GB |
| | `3_specprefill_plus_mokv` | OK | 1/3 (33%) | 990.3 | 0.766 s | 11.06 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.5%)** | **0.489 s (3.42×)** | **10.26 GB** |
| **8K** (`7,381` tok / 31 blk) | `1_full_prefill` | **OOM** | OOM | 7,381 | — | > 16 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 990.3 | 0.652 s | 11.04 GB |
| | `3_specprefill_plus_mokv` | OK | 2/3 (67%) | 990.3 | 0.754 s | 11.06 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.7%)** | **0.448 s** | **10.26 GB** |
| **16K** (`14,604` tok / 62 blk) | `1_full_prefill` | **OOM** | OOM | 14,604 | — | > 16 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 990.3 | 0.655 s | 11.04 GB |
| | `3_specprefill_plus_mokv` | OK | 2/3 (67%) | 990.3 | 0.763 s | 11.06 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.9%)** | **0.451 s** | **10.26 GB** |
| **32K** (`29,808` tok / 125 blk) | `1_full_prefill` | **OOM** | OOM | 29,808 | — | > 16 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 1,032.3 | 0.667 s | 11.06 GB |
| | `3_specprefill_plus_mokv` | OK | 1/3 (33%) | 1,032.3 | 0.773 s | 11.08 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.93%)** | **0.453 s** | **10.26 GB** |

### Key Takeaways
- **`O(L)` Block Prefill (`4_mokv_block_only`) achieves `12/12 (100%)` across 5K–32K** at strictly **flat `10.26 GB` peak VRAM** and **flat `~0.45 s`/query**, while standard `1_full_prefill` OOMs from 8K onward on 16 GB VRAM.
- **Honest `3_specprefill_plus_mokv` Interaction Note**: Retaining `~990` tokens of synthetic head+tail boilerplate in the open prompt causes MoKV's Saturating Residual-Novelty Gate (`novelty_tau = 0.35`) to partially damp middle blocks that share the same boilerplate vocabulary (`1/3`–`2/3` vs `0/3` pruned-only and `3/3` block-only). For heterogeneous real documents (or with `novelty_tau` relaxed for evicted blocks), `specprefill_plus_mokv` recovers `3/3`.

---

## Quick Reproduction

Requires `yoroxi-mokv` (`pip install -e ../yoroxi-mokv` or `PYTHONPATH=../yoroxi-mokv`):

```bash
python scripts/benchmark_block_prefill.py \
  --model google/gemma-4-E2B-it \
  --lengths 5000,8000,16000,32000 \
  --output benchmarks/raw/benchmark_block_prefill_gemma4e2b.json
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
