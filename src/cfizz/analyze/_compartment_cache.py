"""Validate compartment exports before reusing a previous eigensolve."""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..io.identifiers import read_chromosome


def _encode(value):
    return value.item() if isinstance(value, np.generic) else str(value)


def load_exports(directory, suffix, parameters, bins):
    """Read only if the key and all four checksums match the same generation."""
    try:
        manifest = json.loads((directory / f"compartment_parameters.{suffix}.json").read_text())
        if not isinstance(manifest, dict):
            return None
        checksums = manifest.pop("output_sha256", {})
        if manifest != json.loads(json.dumps(parameters, default=_encode)):
            return None
        for name in ("eigenvalues", "compartment_labels", "compartment_qc", "eigenvector"):
            content = (directory / f"{name}.{suffix}.tsv").read_bytes()
            if hashlib.sha256(content).hexdigest() != checksums[name]:
                return None
            if name == "eigenvector":
                vectors = content

        components = [f"E{i+1}" for i in range(parameters["n_eigs"])]
        labels = ["compartment", "phasing_status", "assignment_reason"]
        axis = ["chrom", "start", "end"]
        # Preserve literal chromosome names, empty reasons and exact float64 values.
        table = pd.read_csv(
            io.BytesIO(vectors), sep="\t", float_precision="round_trip",
            usecols=axis + components + labels, keep_default_na=False,
            converters={"chrom": read_chromosome},
            dtype=dict.fromkeys(components, float),
            na_values={c: [""] for c in components},
        )
        positions = pd.MultiIndex.from_frame(bins[axis]).get_indexer(
            pd.MultiIndex.from_frame(table[axis]))
        if (positions < 0).any() or table.duplicated(axis).any():
            return None
        # Restore the original index, category order, weights and extra bin columns.
        result = bins.iloc[positions].copy()
        for col in components + labels:
            result[col] = table[col].to_numpy()
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_exports(directory, suffix, parameters, **tables):
    """Stage complete files on the same filesystem and publish the manifest last."""
    with TemporaryDirectory(dir=directory) as tmp:
        hashes = {}
        files = []
        for name, table in tables.items():
            path = Path(tmp) / f"{name}.{suffix}.tsv"
            table.to_csv(path, sep="\t", index=False)
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append(path)
        manifest = Path(tmp) / f"compartment_parameters.{suffix}.json"
        manifest.write_text(json.dumps(dict(parameters, output_sha256=hashes),
                                       indent=2, default=_encode) + "\n")
        for path in files + [manifest]:
            path.replace(directory / path.name)
