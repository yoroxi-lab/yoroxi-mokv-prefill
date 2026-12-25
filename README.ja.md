# yoroxi-mokv-prefill

[English README (README.md)](README.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv)

**少ない VRAM でも、長いプロンプトを精度を落とさず高速に読むための仕組みです。**

---

## 何が嬉しいのか？

1. **メリット①：少ない VRAM でも VRAM 消費を一定に保てる（素朴な HuggingFace 一括 Prefill との比較）**
   - 素朴な HuggingFace PyTorch Prefill（`logits_to_keep=1` や Chunked Prefill なしの `model(input_ids=...)`）では、全系列の `[1, L, vocab]` logits 実体化により 16 GB GPU で 8K〜32K トークンで OOM になります（`gemma-4-E2B-it` は 8K、`Qwen3-0.6B` は 32K で OOM）。※注：vLLM / SGLang / `llama.cpp` 等の最適化エンジンや `logits_to_keep=1` ではこの logits 由来 OOM は回避できます（詳細は [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) を参照）。
   - `yoroxi-mokv-prefill` では文書を `256` トークン単位の `.mokv` 記憶ブロックに分割するため、**VRAM 使用量が完全一定** になります（2B で `10.26 GB` 一定、0.6B で `1.27 GB` 一定、5K〜32K 全域で OOM ゼロ）。
2. **メリット②：事前変換済みの長文に対する繰り返し質問を高速化**
   - 初回のブロック記憶化（複数質問で償却可能。例：30B MoE の Eager 一括変換は `129.97 s`、またはオンデマンド Lazy 変換）の後は、質問時に短い質問文だけを読み込み必要ブロックだけをその場でロードするため、5K〜16K で最大 **`3.8×` 高速**、26B〜30B MoE でも 1 クエリあたり **`2.0×〜2.6×` 高速**（プロンプト `-98.7%`）に応答できます。
3. **純粋な剪定手法（SpecPrefill 等）との違い（剪定失敗ストレステスト）**
   - 純粋な剪定手法では、重要事実を含むブロックが誤って剪定されると情報が永久に失われます。
   - 本リポジトリのベンチマークは最悪ケースのストレステストとして「針を含む中間ブロックを強制剪定した条件（構造上 `0/3`）」を用意し、退避した `.mokv` から回答時に呼び戻す **MoKV セーフティネット** が精度を救済できるかを検証しました。`Qwen3-0.6B`・`Gemma-4-26B-A4B`・`Qwen3-Swallow-30B-A3B` で **`3/3 (100%)`** に回復（`gemma-4-E2B-it` のハイブリッド Safety Net は **`6/12 = 50%`**、純粋な `MoKV Block-Only` は全モデル **`12/12 = 100%`**）。

```
素朴な HF 全文読み込み:   [========== 16K〜32K 文書 ==========] ──► VRAM 消費が激増（16 GB で OOM）・遅い
中間剪定ストレステスト:   [先頭] ...剪定（消失）... [末尾]       ──► 最悪ケースの剪定損失（構造上 0/3）
MoKV セーフティネット:    [先頭] ...退避して .mokv 保存... [末尾] ──► 必要ブロックを呼び戻す（Qwen/26B/30B: 3/3、E2B: 6/12）
MoKV ブロック方式 (O(L)): [256 tok .mokv 記憶群] + [短い質問]    ──► VRAM 完全一定、文書トークン +0、全モデル 12/12 (100%)
```

---

## 主な実測結果（単一 16 GB RTX 5060 Ti）

*各長の合成ニードル試験は `N=3` です。全計測表・Lazy vs Eager 変換コスト（30B の Eager `129.97 s` を含む）・`gemma-4-E2B-it` セーフティネット `6/12` の詳細・制約・生 JSON は [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) を参照してください。*

| 実験内容 | 使用モデル | ベースライン | **`yoroxi-mokv-prefill` 使用時** |
|---|---|---|---|
| **5K → 32K 長文読み込み**（Python `yoroxi-mokv`） | `google/gemma-4-E2B-it`（2B） | 素朴な HF で 8K / 16K / 32K **OOM** | **ブロック方式: `12/12 (100%)`**、VRAM **`10.26 GB` 一定**、5K で **`3.42×` 高速** *(セーフティネット併用は `6/12 = 50%`)* |
| **5K → 32K 長文読み込み**（Python `yoroxi-mokv`） | `Qwen/Qwen3-0.6B`（0.6B） | 素朴な HF で 32K **OOM**（16K で `10.61 GB`） | **ブロック方式＆セーフティネット: `12/12 (100%)`**、VRAM **`1.27 GB` 一定**、**`3.82×` 高速** |
| **2 モデル剪定救済**（16K 文書, C++ `mokv-llama`） | `Gemma-4-E4B`（4B）× **`Gemma-4-26B-A4B`**（26B MoE） | 中間剪定ベースライン: **`0/3`**（`3.67 s`） | **セーフティネット: `3/3 (100%)`**（`2.87 s`）；**ブロック方式: `3/3 (100%)`**・**`1.85 s`/問**（プロンプト `-98.7%`） |
| **2 モデル剪定救済**（16K 文書, C++ `mokv-llama`） | `Qwen3-0.6B`（0.6B）× **`Qwen3-Swallow-30B-A3B`**（30B MoE） | 中間剪定ベースライン: **`0/3`**（`7.13 s`） | **セーフティネット: `3/3 (100%)`**；**ブロック方式: `3/3 (100%)`**・**`2.75 s`/問**（**`2.59×` 高速/問**、Eager 事前変換 `129.97 s`） |

---

## クイックスタート

### 方法 A：Python 単体で試す（`yoroxi-mokv`、5K〜32K）

```bash
pip install -r requirements.txt
python scripts/benchmark_block_prefill.py --model google/gemma-4-E2B-it --lengths 5000,8000,16000,32000
python scripts/benchmark_block_prefill.py --model Qwen/Qwen3-0.6B --no-think --lengths 5000,8000,16000,32000
```

### 方法 B：高速なネイティブ C++ で試す（`yoroxi-mokv-llama-example`、26B〜30B MoE や大規模検証向け）

ネイティブ GPU 速度や 26B〜30B クラスの GGUF モデルで試す場合は、[`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) の `mokv-llama` をビルドして以下を実行します：

```bash
python scripts/benchmark_cross_size_specprefill.py \
  --mokv-llama /path/to/mokv-llama \
  --draft-gguf /path/to/small_draft.gguf \
  --target-gguf /path/to/large_target.gguf \
  --target-ngl 22 --blocks 64 --max-tokens 64
```

---

## 詳細ドキュメント・関連リポジトリ

- **詳細ベンチマーク・評価手法・コスト分析・注意点**: [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) | [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)
- **技術論文**: [`paper/mokv_prefill_paper.ja.md`](paper/mokv_prefill_paper.ja.md) | [`paper/mokv_prefill_paper.md`](paper/mokv_prefill_paper.md)
- **関連リポジトリ**: [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv)（MoKV 本体 Python ライブラリ） | [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)（パッチ不要の C++ `llama.cpp` 統合実装）

## ライセンス

MIT License（[`LICENSE`](LICENSE) を参照）。
