"""Run the environment's pyHICCUPS script with its legacy import isolated."""
import runpy
import sys

if __name__ == "__main__":
    # HiCPeaks 0.3.9 relies on an incidental re-export removed in statsmodels
    # 0.15. Keep this alias confined to the CLI subprocess.
    from statsmodels.sandbox.stats import multicomp
    from statsmodels.stats.multitest import multipletests

    if not hasattr(multicomp, "multipletests"):
        multicomp.multipletests = multipletests
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0], run_name="__main__")
