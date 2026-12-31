"""Prepare pinned local sources without installing any packages."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

PATCHES = Path(__file__).resolve().parent / "patches"
COOLTOOLS = "b00a878167d49925cb077a3fa90caff429289bcd"
ARCHIVES = {
    "pairtools": (
        "https://github.com/open2c/pairtools/archive/refs/tags/v1.1.3.tar.gz",
        "5d342e18538312d0592b8ab70ff380d3b27e22a5a590c943a17e4b51e543babf",
    ),
    "pybigwig": (
        "https://files.pythonhosted.org/packages/ce/b0/85e0ec7095b3b2d7a17da0837ee13f24756c1b7f8d283e8c3b443e5e2826/pybigwig-0.3.30.tar.gz",
        "0aadc9c43969c4cde2cd502902fe7931ba5e851462862e6c25d15758811ec6e0",
    ),
    "bioframe": (
        "https://github.com/JC-Faulkner/bioframe/archive/3310b410d84dbcff52c0ccaa3b48980d3f97eb5dca813386ebf959444206acea.tar.gz",
        "e6035a4abc7b79569ca10d4caf7cabcee23e65ba08b0af60a795ff331cd33816",
    ),
}


def prepare(output, cache=None):
    if output.exists():
        raise FileExistsError(f"Choose a new source directory: {output}")
    with tempfile.TemporaryDirectory(prefix="cfizz-src-") as temp:
        tmp = Path(temp)
        staged = tmp / "sources"
        staged.mkdir()
        if cache:
            repo = cache / "cooltools"
        else:
            repo = tmp / "cooltools"
            subprocess.run(["git", "init", "-q", repo], check=True)
            subprocess.run(["git", "fetch", "-q", "--depth=1",
                            "https://github.com/JC-Faulkner/cooltools.git", COOLTOOLS],
                           cwd=repo, check=True)
        archive = tmp / "cooltools.tar"
        subprocess.run(["git", "archive", "-o", archive, COOLTOOLS], cwd=repo, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(staged / "cooltools-local", filter="data")
        for package, (url, digest) in ARCHIVES.items():
            name = package + ".tar.gz"
            source = (cache or tmp) / name
            if not cache:
                with urlopen(url, timeout=120) as stream, source.open("wb") as out:
                    shutil.copyfileobj(stream, out)
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected upstream archive: {name}")
            directory = tmp / package
            with tarfile.open(source) as tar:
                tar.extractall(directory, filter="data")
            (tree,) = directory.iterdir()
            if package == "pybigwig":
                (tree / "setup.py").chmod(0o644)
            name = "pyBigWig" if package == "pybigwig" else package
            tree.rename(staged / (name + "-local"))
        for tree in staged.iterdir():
            if tree.name != "bioframe-local":
                delta = PATCHES / (tree.name.removesuffix("-local").lower() + ".patch")
                subprocess.run(["git", "apply", "--whitespace=nowarn", delta], cwd=tree, check=True)
            # Exclude upstream packaging products and publishing workflows.
            for path in [tree / ".github", *tree.glob("*.egg-info")]:
                if path.is_dir():
                    shutil.rmtree(path)
            (tree / "PKG-INFO").unlink(missing_ok=True)
        shutil.copytree(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, help="Offline directory with cooltools Git checkout, "
                        "pairtools.tar.gz, pybigwig.tar.gz and bioframe.tar.gz")
    args = parser.parse_args()
    prepare(args.output.resolve(), args.cache.resolve() if args.cache else None)
