# Annotate Word Difficulty / 単語難易度付与ツール

## Overview / 概要
- **EN:** Scripts for calculating vocabulary difficulty scores using CEFR-style dictionaries, lemmatizing input terms, and exporting annotated CSVs plus visual/statistical summaries.
- **JA:** CEFR形式の語彙データを用いて入力語の難易度スコアを算出し、CSV出力や統計・可視化を行うスクリプト群です。

## Requirements / 必要環境
- **EN:** Install dependencies with `pip install -r requirements.txt` (Python 3.9+ recommended).
- **JA:** `pip install -r requirements.txt`（Python 3.9以上推奨）で依存ライブラリをインストールしてください。

## Usage / 使い方
1. **Prepare inputs / 入力データの準備**
   - **EN:** Create a vocabulary CSV containing at least `headword` and `difficulty` columns, and a text file (one term per line) for the dataset you want to annotate.
   - **JA:** 「headword」と「difficulty」列を含む語彙CSVと、難易度を付与したい語を1行1語で並べたテキストファイルを用意します。
2. **Run the generator / スクリプトの実行**
   ```bash
   python scripts/generate_difficulty.py \
     --vocab data/cefr_vocab.csv \
     --terms data/lis.txt \
     --output out/difficulty.csv \
     --histogram-output out/difficulty_hist.png \
     --nan-output out/nan_terms.txt
   ```
   - **EN:** Adjust paths or column names with `--headword-column` / `--difficulty-column`, choose the spaCy model via `--spacy-model`, and change histogram bins with `--histogram-bins`.
   - **JA:** パスや列名が異なる場合は `--headword-column` / `--difficulty-column` で指定し、`--spacy-model` で使用するspaCyモデル、`--histogram-bins` でヒストグラムのビン数を変更できます。
3. **Review outputs / 出力の確認**
   - **EN:** The script prints difficulty distributions/statistics, saves the annotated CSV, writes a histogram PNG, and records terms that remained NaN to the specified TXT file.
   - **JA:** 実行すると難易度分布と統計情報がコンソールに表示され、難易度付きCSV、ヒストグラムPNG、NaNのままの語リストTXTが保存されます。

## Notes / 補足
- **EN:** Install the requested spaCy model beforehand (e.g., `python -m spacy download en_core_web_sm`). GPU is optional; CPU runs are sufficient for moderate lists.
- **JA:** 事前に必要なspaCyモデル（例: `python -m spacy download en_core_web_sm`）をダウンロードしてください。GPUは必須ではなく、中規模の語リストならCPUで十分です。
