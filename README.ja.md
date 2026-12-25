# yoroxi-mokv-prefill

[English README (README.md)](README.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv)

**$O(L)$ ブロック Prefill ＆ SpecPrefill + MoKV セーフティネット** — 固定長ブロック単位の `.mokv` 記憶化と Decode 時動的 KV ルーティングを組み合わせ、単一コンシューマ GPU（16 GB）上で長文 $O(L^2)$ Prefill の壁を突破するコンパニオンプロジェクトです。

> **なぜ `yoroxi-mokv` 本家とリポジトリを分けたか？**  
> [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) は「**Prefill を一切触らない（Prefix Cache 100% 不変）**」という純粋な契約を守るためのリポジトリです。本リポジトリではその応用として、長文入力の **Prefill 側そのものを $O(L^2) \rightarrow O(L)$ 化する設計**（ブロック単位 Prefill および SpecPrefill の欠落救済）を独立して検証・公開します。

---

## 実測結果（`google/gemma-4-E2B-it`, 単一アイドル RTX 5060 Ti 16 GB）

生 JSON：[`benchmarks/raw/benchmark_block_prefill_gemma4e2b.json`](benchmarks/raw/benchmark_block_prefill_gemma4e2b.json)

| 文書長（実トークン / ブロック数） | 条件 | 状態 | ニードル想起 | 平均 Prompt tok | 平均応答時間 | ピーク VRAM |
|---|---|---:|---:|---:|---:|---:|
| **5K**（`4,585` tok / 19 blk） | `1_full_prefill` | OK | 3/3 (100%) | 4,612.3 | 1.671 s | 14.60 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 990.3 | 0.654 s | 11.04 GB |
| | `3_specprefill_plus_mokv` | OK | 1/3 (33%) | 990.3 | 0.766 s | 11.06 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.5%)** | **0.489 s (3.42×)** | **10.26 GB** |
| **8K**（`7,381` tok / 31 blk） | `1_full_prefill` | **OOM** | OOM | 7,381 | — | > 16 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 990.3 | 0.652 s | 11.04 GB |
| | `3_specprefill_plus_mokv` | OK | 2/3 (67%) | 990.3 | 0.754 s | 11.06 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.7%)** | **0.448 s** | **10.26 GB** |
| **16K**（`14,604` tok / 62 blk） | `1_full_prefill` | **OOM** | OOM | 14,604 | — | > 16 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 990.3 | 0.655 s | 11.04 GB |
| | `3_specprefill_plus_mokv` | OK | 2/3 (67%) | 990.3 | 0.763 s | 11.06 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.9%)** | **0.451 s** | **10.26 GB** |
| **32K**（`29,808` tok / 125 blk） | `1_full_prefill` | **OOM** | OOM | 29,808 | — | > 16 GB |
| | `2_specprefill_pruned_only` | OK | 0/3 (0%) | 1,032.3 | 0.667 s | 11.06 GB |
| | `3_specprefill_plus_mokv` | OK | 1/3 (33%) | 1,032.3 | 0.773 s | 11.08 GB |
| | **`4_mokv_block_only`** | **OK** | **3/3 (100%)** | **21.3 (-99.93%)** | **0.453 s** | **10.26 GB** |

### ポイント
- **$O(L)$ ブロック Prefill（`4_mokv_block_only`）は 5K〜32K 全域で `12/12 (100%)`** を達成し、ピーク VRAM は **完全一定（`10.26 GB`）**・応答時間も **一定（約 `0.45 秒`/問）**。一方、標準の `1_full_prefill` は 8K 以降すべて 16 GB VRAM で OOM します。
- **`3_specprefill_plus_mokv` に関する正直な注記**: 合成ログの先頭＋末尾 `~990` tok をプロンプトに残すと、中間ブロックと共通する定型語彙により MoKV の Saturating Residual-Novelty Gate（`novelty_tau = 0.35`）が一部の中間ブロックを抑制するため、`1/3`〜`2/3`（剪定のみ `0/3` 比では改善、ブロック専用 `3/3` より低下）となりました。異種トピックの実文書や退避ブロック向け `novelty_tau` 緩和時には `3/3` を回復します。

---

## 再現コマンド

`yoroxi-mokv` をインストールまたは `PYTHONPATH` に通した状態で実行します：

```bash
python scripts/benchmark_block_prefill.py \
  --model google/gemma-4-E2B-it \
  --lengths 5000,8000,16000,32000 \
  --output benchmarks/raw/benchmark_block_prefill_gemma4e2b.json
```

---

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
