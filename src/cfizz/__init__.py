"""Analyze and visualize Hi-C and Micro-C contact maps and genomic tracks."""

__version__ = "0.2.0"
__author__ = "cfizz developers"

from . import io
from . import analyze
from . import viz
from . import api
from . import utils


def version():
    """Return the package version."""
    return __version__

__all__ = [
    "io",
    "analyze",
    "viz",
    "api",
    "utils",
    "version",
]
