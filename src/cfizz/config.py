"""
Configuration settings for cfizz package.
"""

from matplotlib.font_manager import fontManager

DEFAULT_FONT_FAMILY = "Arial" if any(f.name == "Arial" for f in fontManager.ttflist) else "DejaVu Sans"
DEFAULT_PLOT_STYLE = {"font.family": DEFAULT_FONT_FAMILY, "font.size": 5}

# Default resolutions for Hi-C data (in bp)
DEFAULT_RESOLUTIONS = [10000, 25000, 50000, 100000, 250000, 500000, 1000000]

# Default chromosome names
DEFAULT_CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]

# Color schemes
DEFAULT_CMAP = "Reds"
DIFF_CMAP = "RdBu_r"
SADDLE_CMAP = "coolwarm"

# Plot settings
DEFAULT_DPI = 300
PUBLICATION_DPI = 600
# SVG output: rasterized heatmaps are embedded as PNG inside the SVG.
# A high rasterization dpi keeps them sharp when zoomed in a browser.
DEFAULT_SVG_DPI = 1000

# Parallel processing
DEFAULT_N_JOBS = 8
MAX_N_JOBS = 32

# File extensions
SUPPORTED_COOL_EXTENSIONS = [".cool", ".mcool", ".cool.gz"]
SUPPORTED_MATRIX_EXTENSIONS = [".npy", ".npz"]
SUPPORTED_TRACK_EXTENSIONS = [".bw", ".bigwig", ".bed", ".gtf", ".gff"]

# Cache settings
CACHE_DIR = "~/.cfizz/cache"
