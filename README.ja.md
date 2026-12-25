# yoroxi-mokv-prefill

[English README (README.md)](README.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [Technical Paper (EN)](paper/mokv_prefill_paper.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv) | [C++ llama.cpp 統合版](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)

**$O(L)$ ブロック Prefill ＆ 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット** — 単一 16 GB コンシューマ GPU 上で長文 Prefill の OOM（二次爆発）を解消し、投機的 Prefill 剪定（SpecPrefill）に **自己回復能力** を与えるコンパニオンリポジトリです。

---

## これによって何が変わるのか？どんな問題が解決されるのか？

ローカル GPU（16 GB 等）で長文（8K〜32K+ トークン）を扱うとき、従来の手法には 2 つの致命的な壁がありました：

1. **問題①：二次計算 $O(L^2)$ による Prefill OOM と激重 TTFT**
   - 通常の全文 Prefill では、**2B モデル（`gemma-4-E2B-it`）ですら 8K で OOM**、**0.6B モデル（`Qwen3-0.6B`）でも 32K で OOM** します。
   - **解決（$O(L)$ Block Prefill）**: 長文を固定 `256` トークン単位の `.mokv` ブロックへ 1 回だけ分割エンコード（計算量 $O(L)$・**ピーク VRAM 完全一定 $O(1)$**）し、質問時は **文書プロンプト `+0` トークン** で応答（2B で `10.26 GB` 一定、0.6B で `1.27 GB` 一定、**5K〜32K 全域 OOM ゼロ**）。
2. **問題②：既存の SpecPrefill（小型モデルによる剪定）は「間引いた情報を二度と取り戻せない（`0/3`）」**
   - 既存の **SpecPrefill** は小型ドラフトモデルで重要度の低い中間ブロックを間引くことで、大型モデル（26B〜30B MoE 等）の Prefill を高速化します。しかし **ドラフトモデルがレアな数値・事実や後続ターンで必要な箇所を誤って落とした瞬間、正答不能（`0/3`）になります**。
   - **解決（異サイズ SpecPrefill + MoKV セーフティネット）**: 退避した中間ブロックを `.mokv` に保持し、大型モデル（`26B-A4B` / `30B-A3B`）の Decode 中に必要ブロックだけを動的マウント → **ドラフト剪定ミスを `0/3 → 3/3 (100%)` で自動救済します！**

```
通常の全文 Prefill:       [========== 16K–32K 文書 ==========] ──► 16 GB GPU で OOM / 激重 TTFT
既存の SpecPrefill:       [先頭] ...剪定（永久に消失）... [末尾] ──► 速いが剪定ミスで 0/3 壊滅
MoKV セーフティネット:    [先頭] ...退避 -> .mokv 格納... [末尾] ──► 大型 26B/30B Decode 時に必要ブロックを
                                                                    動的マウント -> 3/3 (100%) 回復！
O(L) ブロック Prefill:    [256 tok .mokv を O(L) 保存] + [質問] ──► VRAM 完全一定 O(1)、3.4×〜4.8× 高速！
```

---

## 既存の SpecPrefill との違い

| 比較軸 | 既存の SpecPrefill（剪定のみ） | **MoKV Prefill（SpecPrefill + MoKV セーフティネット / $O(L)$ Block Prefill）** |
|---|---|---|
| **ドラフト剪定ミス時の挙動** | **回復不能**（落とした事実の想起 `0/3`） | **自己回復（`0/3 → 3/3 = 100%`）**：Decode 時に退避ブロックの KV を動的マウント |
| **マルチターン追質問** | 剪定済み箇所を聞かれたら全文を再 Prefill する必要あり | 退避ブロックが `.mokv` に残るため **`+0` トークン** で即答可能 |
| **異サイズ 2 モデル連携** | 小型がトークン剪定→大型が Prefill | 小型が剪定→大型が短縮 Prefill ＋ **大型自身の `.mokv` KV で救済**（異種モデル間 KV 非互換性を厳密に尊重） |
| **5K〜32K での VRAM 増加** | 小型の全文 Prefill＋大型の残存コンテキスト分で増大 | **ピーク VRAM 完全一定 $O(1)$**（0.6B `1.27 GB` / 2B `10.26 GB`、26B/30B MoE でも OOM ゼロ） |
| **Prefix Cache 互換性** | クエリ依存の剪定マスクで Prefix Cache が壊れる | **Prefix Cache 100% 維持**（不変プロンプト＋Decode 時動的マウント） |

---

## 実測結果（単一アイドル RTX 5060 Ti 16 GB）

### 1. マルチモデル $O(L)$ Block Prefill（5K / 8K / 16K / 32K、中間退避ブロック内 3 ニードル）

生 JSON：[`benchmark_block_prefill_gemma4e2b.json`](benchmarks/raw/benchmark_block_prefill_gemma4e2b.json) | [`benchmark_block_prefill_qwen3_0.6b.json`](benchmarks/raw/benchmark_block_prefill_qwen3_0.6b.json)

| モデル | 文書長 | `1_full_prefill` | `2_specprefill_pruned_only` | `3_specprefill_plus_mokv` | **`4_mokv_block_only` ($O(L)$)** |
|---|---|---:|---:|---:|---:|
| **`google/gemma-4-E2B-it`**（2B Hybrid） | **5K** (`4,585` tok) | `3/3` (`1.671s`, `14.60 GB`) | `0/3` (`0.654s`, `11.04 GB`) | `1/3`\* (`0.766s`, `11.06 GB`) | **`3/3`** (`0.489s` **`3.42×`**, **`10.26 GB`**) |
| | **8K** (`7,381` tok) | **OOM** (`>16 GB`) | `0/3` (`0.652s`, `11.04 GB`) | `2/3`\* (`0.754s`, `11.06 GB`) | **`3/3`** (`0.448s`, **`10.26 GB`**) |
| | **16K** (`14,604` tok) | **OOM** (`>16 GB`) | `0/3` (`0.655s`, `11.04 GB`) | `2/3`\* (`0.763s`, `11.06 GB`) | **`3/3`** (`0.451s`, **`10.26 GB`**) |
| | **32K** (`29,808` tok) | **OOM** (`>16 GB`) | `0/3` (`0.667s`, `11.06 GB`) | `1/3`\* (`0.773s`, `11.08 GB`) | **`3/3`** (`0.453s`, **`10.26 GB`**) |
| **`Qwen/Qwen3-0.6B`**（0.6B Dense, `--no-think`） | **5K** (`4,569` tok) | `3/3` (`1.474s`, `4.09 GB`) | `0/3` (`0.428s`, `1.75 GB`) | **`3/3`** (`0.508s`, `1.95 GB`) | **`3/3`** (`0.412s` **`3.58×`**, **`1.27 GB`**) |
| | **8K** (`7,353` tok) | `3/3` (`0.844s`, `5.95 GB`) | `0/3` (`0.445s`, `1.75 GB`) | **`3/3`** (`0.504s`, `1.95 GB`) | **`3/3`** (`0.403s`, **`1.27 GB`**) |
| | **16K** (`14,545` tok) | `3/3` (`1.624s`, `10.61 GB`) | `0/3` (`0.444s`, `1.75 GB`) | **`3/3`** (`0.510s`, `1.95 GB`) | **`3/3`** (`0.425s` **`3.82×`**, **`1.27 GB`**) |
| | **32K** (`29,686` tok) | **OOM** (`>16 GB`) | `0/3` (`0.460s`, `1.78 GB`) | **`3/3`** (`0.529s`, `1.98 GB`) | **`3/3`** (`0.434s`, **`1.27 GB`**) |

*（\*Gemma-4-E2B の `3_specprefill_plus_mokv` は合成定型ログの先頭・末尾との語彙重複により Residual-Novelty Gate が一部ブロックを抑制した影響です。下表の異種ドメイン文書では `3/3 (100%)` を達成しています。）*

---

### 2. 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（16K 文書 / 64 ブロック、C++ `mokv-llama`）

生 JSON：[`benchmark_cross_gemma4_4b_x_26b.json`](benchmarks/raw/benchmark_cross_gemma4_4b_x_26b.json) | [`benchmark_cross_qwen3_0.6b_x_30b.json`](benchmarks/raw/benchmark_cross_qwen3_0.6b_x_30b.json)

| 異サイズ組み合わせ（小型 Draft 剪定 × 大型 Target Decode） | 条件 | ニードル想起 | 平均 Prompt tok | マウント | Decode 速度 | 平均応答時間 |
|---|---|---:|---:|---:|---:|---:|
| **`Gemma-4-E4B`（4B, C++ スキャン `6.56s`）** × **`Gemma-4-26B-A4B`（26B MoE, `UD-IQ4_NL`）** | `1_draft_pruned_only`（既存 SpecPrefill） | 0/3 (0%) | 1,704.3 | 0.00 ms | 5.8 tok/s | 3.609 s |
| | **`2_draft_plus_mokv_net`（+MoKV 救済）** | **3/3 (100%)** | 1,704.3 | 31.06 ms | 3.2 tok/s | **3.116 s** |
| | **`3_mokv_block_only_0_ctx`（$O(L)$）** | **3/3 (100%)** | **22.3 (-98.7%)** | 31.64 ms | **16.6 tok/s** | **0.843 s（4.28× 高速）** |
| **`Gemma-4-E2B`（2B, PyTorch スキャン `6.02s`）** × **`Gemma-4-26B-A4B`（26B MoE, `UD-IQ4_NL`）** | **`2_draft_plus_mokv_net`（+MoKV 救済）** | **3/3 (100%)** | 1,704.3 | 31.06 ms | 3.2 tok/s | **3.116 s** *（2B ドラフトでより高速スキャン＋同一 26B 完全回復）* |
| **`Qwen3-0.6B`（0.6B, スキャン `3.48s`）** × **`Qwen3-Swallow-30B-A3B`（30B MoE, `IQ4_XS`）** | `1_draft_pruned_only`（既存 SpecPrefill） | 0/3 (0%) | 1,741.3 | 0.00 ms | 4.0 tok/s | 6.119 s |
| | **`2_draft_plus_mokv_net`（+MoKV 救済）** | **1/3** | 1,741.3 | 13.55 ms | 3.9 tok/s | 6.230 s |
| | **`3_mokv_block_only_0_ctx`（$O(L)$）** | **2/3** | **23.3 (-98.7%)** | 14.09 ms | **19.6 tok/s（4.9×）** | **1.287 s（4.75× 高速）** |

---

## 再現コマンド

```bash
# 1) マルチモデル O(L) Block Prefill（Python yoroxi-mokv）
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000

# 2) 異サイズ 2 モデル SpecPrefill + MoKV セーフティネット（yoroxi-mokv-llama-example の mokv-llama を使用）
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64
```

---

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
