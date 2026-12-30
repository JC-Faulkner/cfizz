"""Lexical identifiers in genomic tables."""

import pandas as pd


def read_chromosome(token: str):
    """Preserve a chromosome field verbatim, treating an empty field as missing."""
    return token if token else pd.NA
