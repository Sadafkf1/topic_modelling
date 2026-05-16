"""
preprocessor.py
---------------
Text preprocessing utilities for LDA topic modelling.

Provides two preprocessing strategies:
  - basic:    tokenisation + stopword removal
  - advanced: basic + lemmatisation + duplicate removal
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim.utils import simple_preprocess

for _resource in ("punkt", "stopwords", "wordnet", "averaged_perceptron_tagger", "omw-1.4"):
    nltk.download(_resource, quiet=True)


class EfficientTextPreprocessor:
    """
    Efficient text preprocessor with memory optimisation for large datasets.

    Parameters
    ----------
    preprocessing_type : str
        Either "basic" or "advanced".
    """

    def __init__(self, preprocessing_type: str = "basic"):
        self.preprocessing_type = preprocessing_type
        self.lemmatizer = WordNetLemmatizer()

        self.stop_words = set(stopwords.words("english"))
        self.stop_words.update([
            "would", "could", "should", "one", "two", "also", "said", "say",
            "get", "go", "know", "may", "need", "like", "make", "see", "time",
            "even", "back", "way", "use", "new", "want", "good", "well", "come",
            "much", "take", "think", "really", "actually", "still", "quite",
        ])

        self.url_pattern = re.compile(
            r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
        )
        self.email_pattern = re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
        )
        self.phone_pattern = re.compile(
            r"(\+\d{1,2}\s)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}"
        )
        self.special_char_pattern = re.compile(r"[^a-zA-Z\s]")
        self.whitespace_pattern = re.compile(r"\s+")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def preprocess_batch(self, texts: list) -> list:
        """Process a batch of texts efficiently."""
        if self.preprocessing_type == "basic":
            return [self.preprocess_text_basic(text) for text in texts]
        return [self.preprocess_text_advanced(text) for text in texts]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def clean_text(self, text: str) -> str:
        """Basic text cleaning shared by both strategies."""
        if pd.isna(text) or text == "":
            return ""
        text = str(text).lower()
        text = self.url_pattern.sub("", text)
        text = self.email_pattern.sub("", text)
        text = self.phone_pattern.sub("", text)
        text = self.special_char_pattern.sub(" ", text)
        text = self.whitespace_pattern.sub(" ", text)
        return text.strip()

    def preprocess_text_basic(self, text: str) -> list:
        """Basic preprocessing: clean + tokenise + remove stopwords."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return []
        tokens = simple_preprocess(cleaned, deacc=True, min_len=2, max_len=20)
        return [t for t in tokens if t not in self.stop_words and len(t) >= 3]

    def preprocess_text_advanced(self, text: str) -> list:
        """Advanced preprocessing: basic + lemmatisation + deduplication."""
        tokens = self.preprocess_text_basic(text)
        if not tokens:
            return []
        lemmatized = [self.lemmatizer.lemmatize(t) for t in tokens]
        seen: set = set()
        result = []
        for token in lemmatized:
            if token not in seen:
                seen.add(token)
                result.append(token)
        return result
