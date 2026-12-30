"""Build HiCPeaks 0.3.9+cfizz.1 with the public statsmodels API and float64 counts."""
import argparse
import hashlib
from pathlib import Path

from wheel.wheelfile import WheelFile

SHA256 = "4011ad2a119bba4905f7ee5675dbefb4ccafd03d303ecc15819ac466518becb0"
BASE = "hicpeaks-0.3.9"
LOCAL = BASE + "+cfizz.1"


def patch_wheel(source, output_dir):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the original HiCPeaks 0.3.9 wheel")
    edits = {
        "hicpeaks/callers.py": (b"statsmodels.sandbox.stats.multicomp import multipletests",
                                b"statsmodels.stats.multitest import multipletests"),
        "hicpeaks/__init__.py": (b"__version__ = '0.3.9'", b"__version__ = '0.3.9+cfizz.1'"),
        BASE + ".dist-info/METADATA": (b"\nVersion: 0.3.9\n", b"\nVersion: 0.3.9+cfizz.1\n"),
    }
    for script in ("pyHICCUPS", "pyBHFDR"):
        edits[BASE + ".data/scripts/" + script] = (
            b"sparse.diags(Diags, np.arange(num), format='csr')",
            b"sparse.diags(Diags, np.arange(num), format='csr', dtype=np.float64)",
        )
    dest = output_dir / (LOCAL + "-py3-none-any.whl")
    with WheelFile(source) as original, WheelFile(dest, "w") as patched:
        for name in original.namelist():
            if name == BASE + ".dist-info/RECORD":
                continue
            contents = original.read(name)
            if name in edits:
                old, new = edits.pop(name)
                if contents.count(old) != 1:
                    raise ValueError(f"Unexpected contents in {name}")
                contents = contents.replace(old, new)
            info = original.getinfo(name)
            info.filename = name.replace(BASE + ".", LOCAL + ".", 1)
            patched.writestr(info, contents)
        if edits:
            raise ValueError(f"Missing files in HiCPeaks: {sorted(edits)}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(patch_wheel(args.wheel, args.output_dir))
