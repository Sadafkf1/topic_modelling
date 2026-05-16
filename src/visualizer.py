"""
visualizer.py
-------------
Visualisation suite for trained LDA models.

All methods produce inline Matplotlib figures.  The interactive
pyLDAvis visualisation is also supported as a convenience method.
"""

from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis


class LDAVisualizer:
    """
    Comprehensive visualisation suite for LDA models.

    Parameters
    ----------
    figsize : tuple
        Default figure size passed to Matplotlib.
    """

    def __init__(self, figsize: tuple = (15, 10)):
        self.figsize = figsize
        plt.style.use("default")

    # ------------------------------------------------------------------
    # Per-configuration visualisations
    # ------------------------------------------------------------------

    def plot_topic_distribution(self, model, corpus, title: str = "Topic Distribution"):
        """Bar chart showing total probability mass per topic across all documents."""
        doc_topics = [
            model.get_document_topics(doc, minimum_probability=0.01)
            for doc in corpus
        ]

        topic_counts: Counter = Counter()
        for topics in doc_topics:
            for topic_id, prob in topics:
                topic_counts[topic_id] += prob

        fig, ax = plt.subplots(figsize=self.figsize)
        topics = sorted(topic_counts.keys())
        counts = [topic_counts[t] for t in topics]

        bars = ax.bar(topics, counts, color=plt.cm.Set3(np.linspace(0, 1, len(topics))))
        ax.set_xlabel("Topic ID")
        ax.set_ylabel("Total Probability Mass")
        ax.set_title(title)
        ax.set_xticks(topics)

        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{count:.1f}",
                ha="center",
                va="bottom",
            )

        plt.tight_layout()
        plt.show()

    def plot_topic_words(self, model, num_words: int = 10, title: str = "Top Words per Topic"):
        """Horizontal bar charts of the top *num_words* per topic."""
        topics = model.show_topics(num_topics=-1, num_words=num_words, formatted=False)
        n_topics = len(topics)

        fig, axes = plt.subplots(
            nrows=(n_topics + 2) // 3,
            ncols=3,
            figsize=(20, 5 * ((n_topics + 2) // 3)),
        )
        # Always flatten: subplots() returns different shapes depending on nrows/ncols
        axes = np.array(axes).flatten()

        for idx, (topic_id, words) in enumerate(topics):
            if idx >= len(axes):
                break
            words_list = [word for word, _ in words]
            scores = [score for _, score in words]
            y_pos = np.arange(len(words_list))

            axes[idx].barh(y_pos, scores, color=plt.cm.Set2(idx % 8))
            axes[idx].set_yticks(y_pos)
            axes[idx].set_yticklabels(words_list)
            axes[idx].set_xlabel("Probability")
            axes[idx].set_title(f"Topic {topic_id}")
            axes[idx].invert_yaxis()

        for idx in range(len(topics), len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle(title, fontsize=16, y=0.98)
        plt.tight_layout()
        plt.show()

    def create_topic_wordclouds(self, model, title: str = "Topic Word Clouds"):
        """Word-cloud grid — one cloud per topic."""
        topics = model.show_topics(num_topics=-1, num_words=50, formatted=False)
        n_topics = len(topics)

        fig, axes = plt.subplots(
            nrows=(n_topics + 2) // 3,
            ncols=3,
            figsize=(20, 6 * ((n_topics + 2) // 3)),
        )
        # Always flatten: subplots() returns different shapes depending on nrows/ncols
        axes = np.array(axes).flatten()

        for idx, (topic_id, words) in enumerate(topics):
            if idx >= len(axes):
                break
            word_freq = {word: float(score) for word, score in words}
            wordcloud = WordCloud(
                width=400,
                height=300,
                background_color="white",
                colormap="viridis",
                max_words=30,
                relative_scaling=0.5,
                random_state=42,
            ).generate_from_frequencies(word_freq)

            axes[idx].imshow(wordcloud, interpolation="bilinear")
            axes[idx].set_title(f"Topic {topic_id}", fontsize=14)
            axes[idx].axis("off")

        for idx in range(len(topics), len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Cross-model comparison
    # ------------------------------------------------------------------

    def plot_coherence_comparison(
        self,
        coherence_scores: list,
        labels: list,
        title: str = "Model Coherence Comparison",
    ):
        """Bar chart comparing C_v coherence across all four configurations."""
        fig, ax = plt.subplots(figsize=(12, 6))
        x_pos = np.arange(len(labels))
        bars = ax.bar(
            x_pos,
            coherence_scores,
            color=["skyblue", "lightcoral", "lightgreen", "gold"],
        )

        ax.set_xlabel("Model Configuration")
        ax.set_ylabel("Coherence Score (C_v)")
        ax.set_title(title)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha="right")

        for bar, score in zip(bars, coherence_scores):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.001,
                f"{score:.3f}",
                ha="center",
                va="bottom",
            )

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Interactive visualisation
    # ------------------------------------------------------------------

    def create_interactive_topic_visualization(self, model, corpus, dictionary):
        """
        Render an interactive pyLDAvis visualisation.

        Returns the display object on success, or ``None`` if the
        environment does not support it.
        """
        try:
            vis_data = gensimvis.prepare(model, corpus, dictionary, sort_topics=False)
            return pyLDAvis.display(vis_data)
        except Exception as exc:
            print(f"Interactive visualisation failed: {exc}")
            print("This may be due to environment limitations.")
            return None
