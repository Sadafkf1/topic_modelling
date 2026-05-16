"""
lda_processor.py
----------------
Batched data loading, corpus building, and LDA model training.

The BatchedLDAProcessor class handles the full pipeline from raw CSV
to a trained Gensim LdaModel, designed to work within memory constraints
on large datasets by processing documents in configurable batches.
"""

import gc
import multiprocessing

import pandas as pd
from gensim import corpora
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel
from tqdm import tqdm


class BatchedLDAProcessor:
    """
    Efficient LDA processor that handles large datasets in batches.

    Parameters
    ----------
    batch_size : int, optional
        Number of documents per processing batch (default: 50 000).
    n_cores : int, optional
        Number of CPU cores to use (default: all available minus one).
    """

    def __init__(self, batch_size: int = None, n_cores: int = None):
        self.batch_size = batch_size or 50_000
        self.n_cores = n_cores or max(1, multiprocessing.cpu_count() - 1)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_and_prepare_data(self, file_path: str):
        """
        Load a CSV file and prepare it for topic modelling.

        The label column is dropped (clustering task) and very short
        documents are removed.

        Returns
        -------
        df : pd.DataFrame
        text_column : str
        """
        print("Loading dataset...")
        df = pd.read_csv(file_path)

        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

        if "label" in df.columns:
            df = df.drop("label", axis=1)

        text_columns = [col for col in df.columns if df[col].dtype == "object"]
        if not text_columns:
            raise ValueError("No text columns found in the dataset")

        text_column = text_columns[0]
        print(f"Using text column: '{text_column}'")

        df = df.dropna(subset=[text_column])
        df = df[df[text_column].str.len() > 10]

        print(f"Dataset shape after cleaning: {df.shape}")
        return df, text_column

    # ------------------------------------------------------------------
    # Batching
    # ------------------------------------------------------------------

    def create_batches(self, df: pd.DataFrame, text_column: str, n_batches: int = 20) -> list:
        """Split the dataframe into *n_batches* roughly equal text batches."""
        batch_size = len(df) // n_batches + 1
        batches = [
            df[text_column].iloc[i : i + batch_size].tolist()
            for i in range(0, len(df), batch_size)
        ]
        print(f"Created {len(batches)} batches with average size {len(batches[0])}")
        return batches

    def process_batches(self, batches: list, preprocessor) -> list:
        """
        Apply *preprocessor* to every batch and return a flat list of
        tokenised documents.
        """
        all_processed_texts = []

        print(f"Processing {len(batches)} batches...")
        for i, batch in enumerate(tqdm(batches, desc="Processing batches")):
            processed_batch = preprocessor.preprocess_batch(batch)
            all_processed_texts.extend(processed_batch)

            if (i + 1) % 5 == 0:
                gc.collect()

        all_processed_texts = [doc for doc in all_processed_texts if doc]
        print(f"Total processed documents: {len(all_processed_texts)}")
        return all_processed_texts

    # ------------------------------------------------------------------
    # Corpus building
    # ------------------------------------------------------------------

    def create_dictionary_and_corpus(
        self,
        processed_texts: list,
        min_freq: int = 5,
        max_freq: float = 0.8,
    ):
        """
        Build a Gensim Dictionary and BoW corpus from tokenised documents.

        Parameters
        ----------
        min_freq : int
            Minimum absolute document frequency for a token to be kept.
        max_freq : float
            Maximum document-fraction frequency for a token to be kept.

        Returns
        -------
        dictionary : corpora.Dictionary
        corpus : list[list[tuple]]
        """
        print("Creating dictionary and corpus...")

        dictionary = corpora.Dictionary(processed_texts)
        print(f"Dictionary size before filtering: {len(dictionary)}")

        dictionary.filter_extremes(no_below=min_freq, no_above=max_freq, keep_n=10_000)
        print(f"Dictionary size after filtering: {len(dictionary)}")

        corpus = [dictionary.doc2bow(doc) for doc in processed_texts]
        print(f"Corpus size: {len(corpus)}")
        return dictionary, corpus

    # ------------------------------------------------------------------
    # Model training & evaluation
    # ------------------------------------------------------------------

    def train_lda_model(
        self,
        corpus: list,
        dictionary,
        num_topics: int,
        passes: int = 3,
        alpha: str = "auto",
        eta: str = "auto",
    ) -> LdaModel:
        """Train an LDA model with optimised parameters."""
        print(f"Training LDA model with {num_topics} topics...")

        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            random_state=42,
            passes=passes,
            alpha=alpha,
            eta=eta,
            per_word_topics=True,
            chunksize=2_000,
            eval_every=10,
        )
        return model

    def calculate_coherence(self, model: LdaModel, processed_texts: list, dictionary) -> float:
        """Return the C_v coherence score for *model*."""
        coherence_model = CoherenceModel(
            model=model,
            texts=processed_texts,
            dictionary=dictionary,
            coherence="c_v",
        )
        return coherence_model.get_coherence()
