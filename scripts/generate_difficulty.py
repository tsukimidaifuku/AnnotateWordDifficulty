from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import spacy


def load_vocabulary(
    vocab_path: Path,
    headword_column: str,
    difficulty_column: str,
) -> pd.DataFrame:
    vocab_df = pd.read_csv(vocab_path)

    missing_columns = {
        headword_column,
        difficulty_column,
    } - set(vocab_df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Vocabulary file is missing column(s): {missing}")

    subset = vocab_df[[headword_column, difficulty_column]].copy()
    subset = subset.rename(
        columns={
            headword_column: "headword",
            difficulty_column: "difficulty",
        }
    )

    subset["headword"] = subset["headword"].astype(str).str.lower()
    subset["difficulty"] = pd.to_numeric(subset["difficulty"], errors="coerce")

    subset = (
        subset.dropna(subset=["difficulty"])
        .groupby("headword", as_index=False)
        .agg(difficulty=("difficulty", "mean"))
    )

    return subset


def load_terms(txt_path: Path) -> List[str]:
    with txt_path.open(encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def lemmatize_terms(terms: Iterable[str], model: str) -> List[str]:
    nlp = spacy.load(model)
    lemmatized = []

    for term in terms:
        doc = nlp(term.lower())
        lemmas = [token.lemma_ for token in doc]
        lemmatized.append(" ".join(lemmas))

    return lemmatized


def compute_difficulty_scores(
    lemmas: Iterable[str],
    fam_lookup: dict[str, float],
) -> List[float | None]:
    scores: List[float | None] = []

    for lemma in lemmas:
        tokens = lemma.split()
        token_scores = [
            fam_lookup[token]
            for token in tokens
            if token in fam_lookup and fam_lookup[token] is not None
        ]

        if token_scores:
            scores.append(sum(token_scores) / len(token_scores))
        else:
            scores.append(None)

    return scores


def build_dataframe(
    terms: List[str],
    lemmas: List[str],
    scores: List[float | None],
    default_score: float | None,
) -> pd.DataFrame:
    result_df = pd.DataFrame(
        {
            "term": terms,
            "term_lemma": lemmas,
            "difficulty_score": scores,
        }
    )

    if default_score is not None:
        result_df["difficulty_score"] = result_df["difficulty_score"].fillna(
            default_score
        )

    return result_df


def summarize_difficulty(
    df: pd.DataFrame,
    raw_scores: Iterable[float | None],
    column: str = "difficulty_score",
) -> None:
    """
    Print distribution, descriptive statistics, and NaN counts for the difficulty scores.
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataframe.")

    series = df[column]

    print("\n=== Difficulty Score Distribution ===")
    distribution = series.value_counts(dropna=False).sort_index()
    if distribution.empty:
        print("No scores to display.")
    else:
        print(distribution)

    print("\n=== Difficulty Score Summary Statistics ===")
    if series.dropna().empty:
        print("Not enough data to compute statistics.")
    else:
        print(series.describe())

    raw_missing = sum(score is None for score in raw_scores)
    print(f"\nTerms with NaN difficulty_score: {raw_missing}")


def plot_difficulty_histogram(
    series: pd.Series,
    output_path: Path,
    bins: int,
) -> None:
    """
    Save a histogram of the difficulty score distribution to disk.
    """
    clean_series = series.dropna()

    if clean_series.empty:
        print("Skipping histogram generation because no valid difficulty scores exist.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    plt.hist(clean_series, bins=bins, color="#4C72B0", edgecolor="black")
    plt.title("Difficulty Score Distribution")
    plt.xlabel("Difficulty Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Histogram saved to {output_path}")


def save_nan_terms(
    terms: Iterable[str],
    scores: Iterable[float | None],
    output_path: Path,
) -> None:
    """
    Persist the list of terms whose difficulty score could not be determined (NaN).
    """
    missing_terms = [term for term, score in zip(terms, scores) if score is None]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        if not missing_terms:
            f.write("# No terms with NaN difficulty_score\n")
        else:
            for term in missing_terms:
                f.write(f"{term}\n")

    print(
        f"Saved {len(missing_terms)} term(s) with NaN difficulty_score to {output_path}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate difficulty scores for terms using a vocabulary CSV."
    )
    parser.add_argument(
        "--terms",
        type=Path,
        default=Path("data/terms.txt"),
        help="Path to the input text file containing terms (one per line).",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=Path("data/vocab_difficulty.csv"),
        help="Path to the vocabulary CSV containing headword/difficulty columns.",
    )
    parser.add_argument(
        "--headword-column",
        default="headword",
        help="Column name in the vocabulary CSV that contains headwords.",
    )
    parser.add_argument(
        "--difficulty-column",
        default="difficulty",
        help="Column name in the vocabulary CSV that contains difficulty scores.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("difficulty.csv"),
        help="Output path for the generated CSV.",
    )
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_md",
        help="spaCy model to use for lemmatization.",
    )
    parser.add_argument(
        "--default-difficulty",
        type=float,
        default=3.0,
        help=(
            "Fallback difficulty to use when a term is not found in the vocabulary. "
            "Set to a negative value to keep missing scores as NaN."
        ),
    )
    parser.add_argument(
        "--histogram-output",
        type=Path,
        default=Path("difficulty_histogram.png"),
        help="File path to save the difficulty score histogram image.",
    )
    parser.add_argument(
        "--histogram-bins",
        type=int,
        default=20,
        help="Number of bins to use for the histogram.",
    )
    parser.add_argument(
        "--nan-output",
        type=Path,
        default=Path("nan_terms.txt"),
        help="Path to save the list of terms whose difficulty_score remained NaN.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    vocab_df = load_vocabulary(
        args.vocab,
        args.headword_column,
        args.difficulty_column,
    )
    fam_dict = dict(zip(vocab_df["headword"], vocab_df["difficulty"], strict=False))

    terms = load_terms(args.terms)
    lemmas = lemmatize_terms(terms, args.spacy_model)
    scores = compute_difficulty_scores(lemmas, fam_dict)

    default_score = args.default_difficulty
    if default_score is not None and default_score < 0:
        default_score = None

    result_df = build_dataframe(terms, lemmas, scores, default_score)
    summarize_difficulty(result_df, scores)
    plot_difficulty_histogram(
        result_df["difficulty_score"], args.histogram_output, args.histogram_bins
    )
    save_nan_terms(terms, scores, args.nan_output)
    result_df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
