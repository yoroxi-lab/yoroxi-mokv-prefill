# yoroxi-mokv-prefill

[English README (README.md)](README.md) | [詳細ベンチマーク (JA)](benchmarks/RESULTS.ja.md) | [Detailed Benchmarks (EN)](benchmarks/RESULTS.md) | [技術論文 (JA)](paper/mokv_prefill_paper.ja.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv)

**少ない VRAM でも、長いプロンプトを精度を落とさず高速に読むための仕組みです。**

---

## 何が嬉しいのか？

1. **メリット①：少ない VRAM でも、長いプロンプトが読めるようになる**
   - 通常の LLM は長い文書を一度に読み込むため、16 GB GPU では 8K〜32K トークンでメモリ不足（OOM）になります（`gemma-4-E2B-it` は 8K、`Qwen3-0.6B` は 32K で OOM）。
   - `yoroxi-mokv-prefill` では文書を小さな `256` トークン単位の記憶ブロック（`.mokv`）に分けて扱うため、文書がどれだけ長くなっても **VRAM 使用量が完全一定** になります（2B で `10.26 GB` 一定、0.6B で `1.27 GB` 一定、5K〜32K 全域で OOM ゼロ）。
2. **メリット②：長いプロンプトでも高速に読めるようになる**
   - 質問時は短い質問文だけを読み込み、必要な記憶ブロックだけをその場で呼び出すため、5K〜16K の単体モデル計測で最大 **`3.8×` 高速**、26B〜30B MoE モデルでも **`2.0×〜2.6×` 高速**（プロンプト `-98.7%`）に応答できます。
3. **旧来の方法（SpecPrefill 等）との違い**
   - 従来の高速化手法（**SpecPrefill** 等）では、途中の情報を省く（剪定する）ことで高速化する代わりに、重要な情報が抜け落ちて回答の精度が落ちます（`0/3`）。
   - **`yoroxi-mokv-prefill` では省いた情報を `.mokv` に退避し、回答時に必要なブロックだけを呼び戻すため、回答の精度が落ちません**（ニードル想起ベンチマークで `0/3 → 3/3 = 100%`）。

```
通常の全文読み込み:       [========== 16K〜32K 文書 ==========] ──► VRAM 消費が激増（16 GB で OOM）・遅い
従来の SpecPrefill:       [先頭] ...省いた部分（消失）... [末尾] ──► 速いが情報が抜け落ちて精度が落ちる（0/3）
MoKV セーフティネット:    [先頭] ...退避して .mokv 保存... [末尾] ──► 回答時に必要ブロックを呼び戻す -> 3/3 (100%)
MoKV ブロック方式 (O(L)): [256 tok .mokv 記憶群] + [短い質問]    ──► VRAM 完全一定、文書トークン +0、最大 3.8× 高速
```

---

## 主な実測結果（単一 16 GB RTX 5060 Ti）

*詳細な計測表・事前変換コスト（Lazy vs Eager）・ドラフトスキャン時間・適用範囲や注意点・生 JSON は [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) にまとめています。*

| 実験内容 | 使用モデル | 従来手法 | **`yoroxi-mokv-prefill` 使用時** |
|---|---|---|---|
| **5K → 32K 長文読み込み**（Python `yoroxi-mokv`） | `google/gemma-4-E2B-it`（2B） | 8K / 16K / 32K で **OOM** | **`12/12 (100%)`**、VRAM **`10.26 GB` 完全一定**、5K 時点で **`3.42×` 高速** |
| **5K → 32K 長文読み込み**（Python `yoroxi-mokv`） | `Qwen/Qwen3-0.6B`（0.6B） | 32K で **OOM**（16K で `10.61 GB`） | **`12/12 (100%)`**、VRAM **`1.27 GB` 完全一定**（16K 比 **`8.35×` 省メモリ**）、**`3.82×` 高速** |
| **小型＋大型 2 モデル救済**（16K 文書, C++ `mokv-llama`） | `Gemma-4-E4B`（4B）× **`Gemma-4-26B-A4B`**（26B MoE） | 中間を省くと **`0/3`**（`3.67 s`） | セーフティネットで **`3/3 (100%)`**（`2.87 s`）；ブロック方式なら **`3/3 (100%)`**・**`1.85 s`**（`14.7 tok/s`, プロンプト `-98.7%`） |
| **小型＋大型 2 モデル救済**（16K 文書, C++ `mokv-llama`） | `Qwen3-0.6B`（0.6B）× **`Qwen3-Swallow-30B-A3B`**（30B MoE） | 中間を省くと **`0/3`**（`7.13 s`） | セーフティネットで **`3/3 (100%)`**；ブロック方式なら **`3/3 (100%)`**・**`2.75 s`**（`22.4 tok/s`, **`2.59×` 高速**, プロンプト `-98.7%`） |

---

## クイックスタート

### 方法 A：Python 単体で試す（`yoroxi-mokv`、5K〜32K）

```bash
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
