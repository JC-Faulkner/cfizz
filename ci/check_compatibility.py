"""Build one dual-ABI cooltools wheel, then test the installed cfizz wheel twice.

Usage (Linux, Python 3.12): python ci/check_compatibility.py /path/to/cooltools
Use the revision in .github/workflows/compatibility.yml. Both packages build from disposable
source copies. PIP_FIND_LINKS and PIP_NO_INDEX work offline.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv


ROOT = Path(__file__).resolve().parents[1]
NUMPY = ("1.26.4", "2.5.2")


def prepare_cooltools(source, target):
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "build", "dist", "*.egg-info", "*.so", "_numutils.c"))


def environment(path):
    venv.create(path, with_pip=True)
    return path / "bin" / "python"


def run(python, *args):
    subprocess.run([python, "-I", "-m", *args], check=True, cwd=python.parent.parent)


def check(source, work, wheel_dir=None):
    dep = work / "cooltools-src"
    prepare_cooltools(source, dep)
    package = work / "cfizz-src"
    package.mkdir()
    for filename in ("pyproject.toml", "README.md", "LICENSE", "LICENSE-MITNC"):
        shutil.copy2(ROOT / filename, package)
    shutil.copytree(ROOT / "src", package / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))

    builder = environment(work / "builder")
    wheels = work / "wheels"
    pins = ROOT / "ci" / "requirements-py312.txt"
    run(builder, "pip", "install", "-c", pins, "numpy==" + NUMPY[1],
        "setuptools", "wheel", "Cython", "packaging")
    run(builder, "pip", "wheel", "--no-build-isolation", "--no-deps", "--no-cache-dir",
        "--wheel-dir", wheels, dep, package)
    artifacts = sorted(wheels.glob("*.whl"))
    if len(artifacts) != 2:
        raise RuntimeError(f"Expected two wheels, got {artifacts}")
    for version in NUMPY:
        print(f"Testing installed wheels with NumPy {version}", flush=True)
        python = environment(work / version)
        run(python, "pip", "install", "-r", pins, "numpy==" + version, *artifacts)
        run(python, "pip", "check")
        subprocess.run([python, "-I", "-c",
                        "import cfizz, cooltools, numpy, sys, pathlib, hicpeaks, statsmodels, pysam\n"
                        "from cooltools.lib import _numutils\n"
                        "for m in (cfizz, cooltools, _numutils):\n"
                        "    assert pathlib.Path(m.__file__).is_relative_to(sys.prefix), m.__file__\n"
                        "assert numpy.__version__ == sys.argv[1]\n"
                        "assert cooltools.__version__ == '0.8.0'\n", version], check=True)
        run(python, "pytest", "-q", "--import-mode=importlib", "-p", "no:cacheprovider",
            ROOT / "tests")
    if wheel_dir is not None:
        wheel_dir.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            shutil.copy2(artifact, wheel_dir)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cooltools_source", type=Path)
    parser.add_argument("--wheel-dir", type=Path, help="Save both wheels after both test runs pass")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("The compatibility lock targets CPython 3.12")
    with tempfile.TemporaryDirectory(prefix="cfizz-check-") as path:
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=path + "/mpl",
                          OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                          PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", NUMBA_CACHE_DIR=path + "/numba")
        check(args.cooltools_source.resolve(), Path(path), args.wheel_dir)
