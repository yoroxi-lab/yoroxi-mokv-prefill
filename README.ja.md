# yoroxi-mokv-prefill

[English README (README.md)](README.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv)

> **8K〜32K+ の長文を再利用可能な 256 トークン `.mokv` ブロックへ分割 — VRAM 消費 $O(1)$ 一定・繰り返し質問の高速化・剪定セーフティネット。**

---

## なぜ MoKV Prefill なのか？（メリットとトレードオフ）

質問のたびに長文全体を再 Prefill したり、純粋な剪定で重要事実を永久に失ったりする代わりに、`yoroxi-mokv-prefill` は文書を 1 度だけ `256` トークン単位の `.mokv` ブロックへ変換し、Decode 時に必要なブロックだけを動的にマウントします（質問プロンプトの文書トークン `+0`）。

```
素朴な HF 全文読み込み:   [========== 16K〜32K 文書 ==========] ──► VRAM 消費が激増（16 GB で OOM）・遅い
中間剪定ストレステスト:   [先頭] ...剪定（消失）... [末尾]       ──► 最悪ケースの剪定損失（構造上 0/3）
MoKV セーフティネット:    [先頭] ...退避して .mokv 保存... [末尾] ──► 必要ブロックを呼び戻す（Qwen/26B/30B: 3/3、E2B: 6/12）
MoKV ブロック方式 (O(L)): [256 tok .mokv 記憶群] + [短い質問]    ──► VRAM 完全一定、文書トークン +0、全モデル 12/12 (100%)
```

### 比較マトリックス（強みと劣後する点）

| 比較軸 | 通常の全文 Prefill | 純粋な剪定（SpecPrefill 等） | **MoKV Block Prefill & Safety Net** |
|---|:---:|:---:|:---:|
| **長文時のピーク VRAM** | $L$ に比例して増加（素朴 HF で OOM） | 削減 | **$O(1)$ 一定（0.6B・16K で `8.35×` 省メモリ）** |
| **同一長文への繰り返し質問** | 毎回再計算または巨大 KV 常駐 | 高速 | **高速（プロンプト `-98.7%`、最大 `3.82×`）** |
| **誤剪定からの精度回復** | — | **復元不可（ストレステスト `0/3`）** | **救済可能（Qwen/26B/30B で `3/3`、E2B 併用 `6/12`）** |
| **1 回きり（使い捨て）文書のコスト** | **低（事前変換不要）** | **低（単一パス）** | Eager 一括変換時は先行コストが大 |
| **全文横断の密な要約** | **強（全文アテンション）** | 部分的 | **不向き**（`top_k` ブロックの標的想起向け） |
| **モデル間可搬性・ディスク容量** | **追加ファイル不要** | **追加ファイル不要** | モデル固有の `.mokv` ファイルが必要 |

### 向かないケース（トレードオフと制約）
- **1 回きり（使い捨て）の文書**: 初回の Eager ブロック一括変換には相応の計算時間がかかります（複数質問で償却可能）。単発質問には通常 Prefill やオンデマンド Lazy 変換が適します。
- **最適化済み推論エンジンとの比較前提**: OOM 比較の対象は素朴な HuggingFace PyTorch Prefill（`logits_to_keep=1` や Chunked Prefill なしの `model(input_ids=...)`）であり、vLLM / SGLang / `llama.cpp` 等ではこの logits 由来 OOM は回避できます。
- **合成ストレステストの適用範囲**: 各長の試験は合成ニードル `N = 3`・中間ブロック強制剪定（構造上 `0/3`）のストレステストであり、`gemma-4-E2B-it` のハイブリッド Safety Net は `6/12 (50%)` に留まります（純粋な `MoKV Block-Only` は `12/12 = 100%`）。
- **全文横断の密な要約**: 長文からの標的想起向けであり、32K 全文を一度に要約する用途には向きません。

---

## クイックスタート

### 方法 A：Python 単体で試す（`yoroxi-mokv`、5K〜32K）

```bash
pip install -r requirements.txt
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000
```

### 方法 B：高速なネイティブ C++ で試す（`yoroxi-mokv-llama-example`、26B〜30B MoE）

[`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) の `mokv-llama` をビルドして実行します：

```bash
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64
```

---

## ベンチマーク要約（非 MoKV ベースライン比）

| 実験内容 | 使用モデル | 非 MoKV ベースライン | **`yoroxi-mokv-prefill`（ベースライン比）** |
|---|---|---|---|
| **5K → 32K 長文読み込み**（Python） | `google/gemma-4-E2B-it`（2B） | 素朴な HF で 8K / 16K / 32K **OOM** | **ブロック方式: `12/12 (100%)`**、VRAM 一定（OOM 0）、5K で **`3.42×` 高速** *(セーフティネット: `6/12`)* |
| **5K → 32K 長文読み込み**（Python） | `Qwen/Qwen3-0.6B`（0.6B） | 素朴な HF で 32K **OOM** | **ブロック方式＆セーフティネット: `12/12 (100%)`**、16K で **`8.35×` 省メモリ**・**`3.82×` 高速** |
| **2 モデル剪定救済**（16K, C++） | `Gemma-4-E4B` × **`Gemma-4-26B-A4B`**（26B） | 中間剪定: `0/3` | **セーフティネット: `3/3`**（**`1.28×` 高速**）；**ブロック方式: `3/3`**・**`1.98×` 高速/問**（プロンプト `-98.7%`） |
| **2 モデル剪定救済**（16K, C++） | `Qwen3-0.6B` × **`Qwen3-Swallow-30B-A3B`**（30B） | 中間剪定: `0/3` | **セーフティネット: `3/3`**；**ブロック方式: `3/3`**・**`2.59×` 高速/問**（プロンプト `-98.7%`、初回 Eager 変換除く） |

*\*計測環境：単一アイドル RTX 5060 Ti 16 GB。絶対秒数・VRAM（GB）・Lazy vs Eager 変換コスト・注意点・生 JSON は [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) を参照してください。*

---

## 詳細ドキュメント・関連リポジトリ

- **詳細ベンチマーク＆コスト分析**: [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) / [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)
- **技術論文**: [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md) / [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md)
- **エコシステム**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv)（本体 Python） · [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)（パッチ不要 C++ `llama.cpp`） · [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)（2-bit Hybrid MoE PoC）

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
