"""
pipeline.py
-----------
Orchestration layer for the LDA topic modelling pipeline.

Runs four configurations (2 preprocessing strategies x 2 topic counts)
and produces all visualisations and a summary table.

Usage
-----
From the repository root::

    python src/pipeline.py --file sampled_dataset.csv

Or import and call programmatically::

    from src.pipeline import run_complete_lda_analysis
    results = run_complete_lda_analysis("sampled_dataset.csv")
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

# Allow running as `python src/pipeline.py` from the repo root
sys.path.insert(0, str(Path(__file__).parent))

from preprocessor import EfficientTextPreprocessor
from lda_processor import BatchedLDAProcessor
from visualizer import LDAVisualizer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIGURATIONS = [
    {"preprocessing": "basic",    "n_topics": 5,  "name": "Basic_K5"},
    {"preprocessing": "basic",    "n_topics": 15, "name": "Basic_K15"},
    {"preprocessing": "advanced", "n_topics": 5,  "name": "Advanced_K5"},
    {"preprocessing": "advanced", "n_topics": 15, "name": "Advanced_K15"},
]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_complete_lda_analysis(file_path: str) -> dict:
    """
    Run the full LDA analysis across all four configurations.

    Parameters
    ----------
    file_path : str
        Path to the (sampled) training CSV.

    Returns
    -------
    results : dict
        Keyed by configuration name; each value holds the trained model,
        corpus, dictionary, processed texts, and coherence score.
    """
    processor = BatchedLDAProcessor()
    visualizer = LDAVisualizer()

    # Load data once; preprocessing runs inside the loop
    df, text_column = processor.load_and_prepare_data(file_path)
    batches = processor.create_batches(df, text_column, n_batches=20)

    results: dict = {}
    coherence_scores: list = []
    labels: list = []

    for i, config in enumerate(CONFIGURATIONS):
        print(f"\n{'='*60}")
        print(f"CONFIGURATION {i+1}: {config['name']}")
        print(f"{'='*60}")

        preprocessor = EfficientTextPreprocessor(config["preprocessing"])
        processed_texts = processor.process_batches(batches, preprocessor)
        dictionary, corpus = processor.create_dictionary_and_corpus(processed_texts)

        model = processor.train_lda_model(
            corpus=corpus,
            dictionary=dictionary,
            num_topics=config["n_topics"],
            passes=15,
            alpha="auto",
            eta="auto",
        )

        coherence = processor.calculate_coherence(model, processed_texts, dictionary)
        print(f"Coherence Score: {coherence:.4f}")

        results[config["name"]] = {
            "model": model,
            "corpus": corpus,
            "dictionary": dictionary,
            "processed_texts": processed_texts,
            "coherence": coherence,
        }
        coherence_scores.append(coherence)
        labels.append(config["name"])

        # --- Visualisations for this configuration ---
        print(f"\nCreating visualisations for {config['name']}...")

        visualizer.plot_topic_distribution(
            model, corpus,
            title=f"Topic Distribution – {config['name']} (Coherence: {coherence:.3f})",
        )
        visualizer.plot_topic_words(
            model, num_words=8,
            title=f"Top Words per Topic – {config['name']}",
        )
        visualizer.create_topic_wordclouds(
            model,
            title=f"Topic Word Clouds – {config['name']}",
        )

        print(f"\nTopic Summaries for {config['name']}:")
        print("-" * 50)
        for topic_id, words in model.show_topics(num_words=5, formatted=False):
            top_words = [word for word, _ in words[:5]]
            print(f"  Topic {topic_id}: {', '.join(top_words)}")

        gc.collect()

    # --- Cross-model comparison ---
    print(f"\n{'='*60}")
    print("FINAL COMPARISON")
    print(f"{'='*60}")

    visualizer.plot_coherence_comparison(
        coherence_scores, labels,
        title="Coherence Comparison Across All Configurations",
    )

    print("\nSummary Table:")
    print("-" * 80)
    print(f"{'Configuration':<15} {'Topics':<8} {'Preprocessing':<15} {'Coherence':<12}")
    print("-" * 80)
    for i, config in enumerate(CONFIGURATIONS):
        print(
            f"{config['name']:<15} {config['n_topics']:<8} "
            f"{config['preprocessing']:<15} {coherence_scores[i]:<12.4f}"
        )

    best_idx = int(np.argmax(coherence_scores))
    best_config = CONFIGURATIONS[best_idx]
    print(
        f"\nBest Model: {best_config['name']} "
        f"with coherence score {coherence_scores[best_idx]:.4f}"
    )

    return results


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LDA topic modelling pipeline.")
    parser.add_argument(
        "--file",
        required=True,
        help="Path to the training CSV (e.g. sampled_dataset.csv)",
    )
    args = parser.parse_args()

    results = run_complete_lda_analysis(args.file)
    print("\nLDA Topic Modelling Pipeline complete.")
