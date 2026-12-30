"""Summarize replicate, depth or held-out signal concordance per chromosome."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cfizz.analyze import assess_compartment_stability
from cfizz.io.identifiers import read_chromosome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="cfizz eigenvector TSV")
    parser.add_argument("comparison", type=Path, help="Second eigenvector TSV or binned signal TSV")
    parser.add_argument("--signal-column", help="Held-out signal column, if comparing a track")
    args = parser.parse_args()
    tables = [pd.read_csv(path, sep="\t", converters={"chrom": read_chromosome},
                          float_precision="round_trip")
              for path in (args.reference, args.comparison)]
    result = assess_compartment_stability(*tables, signal_column=args.signal_column)
    result.to_csv(sys.stdout, sep="\t", index=False, na_rep="NA")


if __name__ == "__main__":
    main()
