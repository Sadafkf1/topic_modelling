"""
data_loader.py
--------------
Utility for sampling the raw Amazon Polarity dataset and saving
the sample to disk for use in the LDA pipeline.

Dataset
-------
Source: Amazon Polarity Dataset
URL   : https://huggingface.co/datasets/fancyzhx/amazon_polarity

The full training split contains 1 599 137 reviews.  This script
draws a random 10 % sample (~159 900 reviews) to keep memory
use manageable while preserving the class distribution.

Usage
-----
    python src/data_loader.py \
        --input  train.csv \
        --output sampled_dataset.csv \
        --frac   0.1
"""

import argparse

import pandas as pd


def sample_dataset(
    input_path: str,
    output_path: str,
    frac: float = 0.1,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load *input_path*, draw a random *frac* sample, and write it to
    *output_path*.

    Parameters
    ----------
    input_path : str
        Path to the full training CSV (train.csv).
    output_path : str
        Destination path for the sampled CSV.
    frac : float
        Fraction of rows to keep (default: 0.1).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        The sampled dataframe.
    """
    print(f"Loading dataset from {input_path!r}...")
    df = pd.read_csv(input_path)
    print(f"Full dataset shape: {df.shape}")

    sampled_df = df.sample(frac=frac, random_state=random_state)
    sampled_df.to_csv(output_path, index=False)

    print(f"Sampled dataset shape: {sampled_df.shape}")
    print(f"Saved to {output_path!r}")
    return sampled_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample the Amazon Polarity training CSV for LDA analysis."
    )
    parser.add_argument("--input",  required=True,
                        help="Path to the full train.csv")
    parser.add_argument("--output", required=True,
                        help="Destination path for the sampled CSV")
    parser.add_argument("--frac",   type=float, default=0.1,
                        help="Fraction of rows to sample (default: 0.1)")
    args = parser.parse_args()

    sample_dataset(args.input, args.output, args.frac)
