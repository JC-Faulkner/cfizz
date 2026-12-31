"""Build the local stack once and verify its wheels on both NumPy ABIs (Linux, Python 3.12)."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "ci" / "requirements-py312.txt"
NUMPY = ("1.26.4", "2.5.5")


def environment(path):
    venv.create(path, with_pip=True)
    return path / "bin" / "python"


def run(python, *args, cwd=None):
    env = dict(os.environ, PATH=str(python.parent) + os.pathsep + os.environ["PATH"])
    subprocess.run([python, "-I", *args], check=True, cwd=cwd or python.parent.parent, env=env)


def prepare_cooltools(source, target):
    """Copy the current dual-ABI checkout as-is, without rewriting source dependencies."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "build", "dist", "*.egg-info", "*.so", "_numutils.c"))


def build(source, work):
    sources = work / "sources"
    sources.mkdir()
    prepare_cooltools(source, sources / "cooltools")
    for name in ("pairtools", "pyBigWig", "bioframe"):
        origin = source.parent / (name + "-local")
        if not origin.is_dir():
            raise FileNotFoundError(f"Missing {origin}. Run ci/prepare_sources.py first.")
        shutil.copytree(origin, sources / name, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "build", "dist", "*.egg-info", "*.so"))
    cfizz = sources / "cfizz"
    cfizz.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "LICENSE-MITNC"):
        shutil.copy2(ROOT / name, cfizz)
    shutil.copytree(ROOT / "src", cfizz / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    python = environment(work / "builder")
    wheels = work / "wheels"
    wheels.mkdir()
    run(python, "-m", "pip", "install", "-c", PINS, "numpy==" + NUMPY[1],
        "setuptools", "wheel", "Cython", "packaging", "pysam", "hatchling==1.33.0")
    run(python, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
        "--no-cache-dir", "--wheel-dir", wheels, *sorted(sources.iterdir()))
    run(python, "-m", "pip", "download", "--only-binary=:all:", "--no-deps",
        "--dest", work, "hicpeaks==0.3.9")
    run(python, ROOT / "ci/patch_hicpeaks_wheel.py",
        work / "hicpeaks-0.3.9-py3-none-any.whl", cwd=wheels)
    artifacts = sorted(wheels.glob("*.whl"))
    if len(artifacts) != 6:
        raise RuntimeError(f"Unexpected wheels: {artifacts}")
    return artifacts


def check(source, work, wheel_dir=None):
    artifacts = build(source, work)
    for version in NUMPY:
        print(f"Testing installed wheels with NumPy {version}", flush=True)
        python = environment(work / version)
        run(python, "-m", "pip", "install", "-r", PINS, "numpy==" + version, *artifacts)
        run(python, "-m", "pip", "check")
        run(python, "-c", """
import inspect, pathlib, shutil, sys
from importlib.metadata import requires, version
import bioframe, cfizz, cooltools, hicpeaks.callers, numpy, pairtools, pyBigWig, pysam
from click.testing import CliRunner
from cooltools.cli import cli
from cooltools.lib import _numutils
from packaging.requirements import Requirement
from pairtools.lib import dedup_cython, parse_pysam, regions
for m in (bioframe, cfizz, cooltools, _numutils, pairtools, parse_pysam,
          dedup_cython, regions, pyBigWig, pysam):
    assert pathlib.Path(m.__file__).is_relative_to(sys.prefix), m.__file__
assert numpy.__version__ == sys.argv[1]
requirements = [Requirement(item) for item in requires("cfizz") or ()]
cooler_requirements = [item for item in requirements if item.name == "cooler"]
assert cooler_requirements == [Requirement("cooler==0.12.1")], cooler_requirements
assert version("cooler") == "0.12.1"
assert version("bioframe") == bioframe.__version__ == "0.8.0+cfizz.1"
assert version("hicpeaks") == hicpeaks.__version__ == "0.3.9+cfizz.1"
assert version("cooltools") == cooltools.__version__ == "0.8.0"
assert inspect.signature(cooltools.eigs_trans).parameters["random_state"].default is None
help_result = CliRunner().invoke(cli, ["eigs-trans", "--help"])
assert help_result.exit_code == 0, help_result.output
assert "--random-state" in help_result.output and "--seed" in help_result.output, help_result.output
assert version("pairtools") == pairtools.__version__ == "1.2.0"
assert version("pyBigWig") == pyBigWig.__version__ == "0.4.0"
assert pyBigWig.numpy and pyBigWig.remote
assert pathlib.Path(shutil.which("pairtools")).parent == pathlib.Path(sys.prefix) / "bin"
assert shutil.which("samtools"), "samtools is required for BAM tests"
""", version)
        pytest_args = ("-m", "pytest", "-q", "-W", "error", "--import-mode=importlib",
                       "-o", "addopts=", "-p", "no:cacheprovider")
        run(python, *pytest_args, ROOT / "tests")
        # Exercise the actual wheels produced by this driver, including the
        # sources bundled with cfizz that can differ from local checkouts.
        sources = work / "sources"
        run(python, *pytest_args,
            sources / "cooltools/tests/test_eigs_trans_seed.py",
            sources / "cooltools/tests/test_numeric_contracts.py",
            sources / "bioframe/tests/test_cfizz_grouping.py",
            sources / "pairtools/tests",
            sources / "pyBigWig/pyBigWigTest/test.py",
            sources / "pyBigWig/pyBigWigTest/test_numpy_compat.py")
    if wheel_dir is not None:
        wheel_dir.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            shutil.copy2(artifact, wheel_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cooltools_source", type=Path,
                        help="Sibling of pairtools-local, pyBigWig-local and bioframe-local")
    parser.add_argument("--wheel-dir", type=Path, help="Export the verified wheels")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("The compatibility lock targets CPython 3.12")
    with tempfile.TemporaryDirectory(prefix="cfizz-check-") as path:
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=path + "/mpl",
                          OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                          PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", NUMBA_CACHE_DIR=path + "/numba",
                          LDSHARED="gcc -pthread -shared", LDCXXSHARED="g++ -pthread -shared")
        check(args.cooltools_source.resolve(), Path(path), args.wheel_dir)
