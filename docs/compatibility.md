# Testing and using the local cfizz build

## Prepare sources offline

Run source preparation from the cfizz checkout with Python 3.12 and Git.
Use a cache directory containing `cooltools/` (a Git checkout with the pinned
commit and its files), `pairtools.tar.gz`, `pybigwig.tar.gz` and `bioframe.tar.gz`.
The preparation script lists the commit, archive URLs and expected SHA-256
digests. It exports the pinned cooltools commit directly, verifies all three
archives and applies the pairtools and pyBigWig patches. Choose a new output
directory. When updating an offline cache, fetch the revision specified by
`COOLTOOLS` in the preparation script into the cached Git checkout.
[Source preparation script](../ci/prepare_sources.py)

```bash
python ci/prepare_sources.py ../cfizz-sources --cache /path/to/source-cache
```

Continue with the source install in the README. For a fully offline install,
use a Conda environment created from locally available packages and set
`PIP_NO_INDEX=1` and `PIP_FIND_LINKS=/path/to/wheelhouse` with the required pip
dependencies in that directory. Place `hicpeaks-0.3.9-py3-none-any.whl` in the
prepared source directory and skip the HiCPeaks download command.
[English installation](../README.md#installation) · [中文安装说明](../README.zh-CN.md#安装)

## Reproduce trans compartment estimates

After installing the cooltools build from `ci/prepare_sources.py`, set a seed
for trans estimates. This leaves the cfizz cis workflow unchanged.

```bash
cooltools eigs-trans sample.cool --seed 42 -o sample
```

The CLI also accepts `--random-state 42`. In Python, use
`cooltools.eigs_trans(clr, random_state=42)`. The seed controls both rounds
of cis contact imputation and the iterative solver. Omitting it preserves the
unseeded workflow. Use a phasing track to orient eigenvectors for A/B labels.
Recompute earlier trans results if your balancing weights were stored as integers
or the trans coverage sums were close to or below `1e-10`.

## HiCPeaks 0.3.9 with statsmodels 0.15 and SciPy

The [wheel patch](../ci/patch_hicpeaks_wheel.py) verifies the upstream archive,
imports `multipletests` from the public statsmodels module and requests float64
contact matrices in pyHICCUPS and pyBHFDR. The original package license is
included.

## Verify installed wheels on Linux x86-64

Use CPython 3.12 with `venv`, Git, GCC and G++, plus libcurl and zlib headers
and `curl-config` for the pyBigWig build. The workflow also installs `samtools`,
`tabix` and `lz4` for preprocessing. On Ubuntu, you can install the system
dependencies with the following command. [Compatibility workflow](../.github/workflows/compatibility.yml)

```bash
sudo apt-get install build-essential git samtools tabix lz4 libcurl4-openssl-dev zlib1g-dev
```

Run from the cfizz checkout. Use the same source directory as in the README
if you already prepared it.

```bash
python3.12 ci/prepare_sources.py ../cfizz-sources
python3.12 ci/check_compatibility.py ../cfizz-sources/cooltools-local --wheel-dir ../cfizz-wheels
```

The driver builds cfizz, cooltools, pairtools, pyBigWig and Bioframe wheels from
source in a temporary environment with NumPy 2.5.5, Cython 3.3.0, pysam 0.23.3
and Hatchling 1.33.0. It patches the HiCPeaks wheel and installs all six wheels
in separate NumPy 1.26.4 and 2.5.5 environments. Each run checks dependencies,
import locations and the cooltools trans compartment seed options. It also
runs the cfizz tests, including the Hi-C and Micro-C preprocessing fixtures
that start from a BAM file. Each environment also tests seeded trans
decomposition, iterative correction, matrix-vector products in both Cooler
storage modes, Bioframe grouping, and the bundled pairtools and pyBigWig builds.
The HTTP range test serves a local fixture on the loopback interface.
The driver exports the wheels after both runs pass.

cfizz requires cooler 0.12.1 with either NumPy version. The cooler 0.10.4 writer
uses `np.timedelta64(1)`, which raises a deprecation warning with NumPy 2.5.5
and fails when warnings are treated as errors.

To reproduce a tested wheel environment, choose `numpy==1.26.4` or
`numpy==2.5.5` and install in a fresh Python 3.12 environment with the same
system libraries. Use the README's source build for a Conda environment so
pairtools builds against the installed pysam binary.

```bash
python3.12 -m venv ../cfizz-check
../cfizz-check/bin/python -m pip install -r ci/requirements-py312.txt numpy==1.26.4 ../cfizz-wheels/*.whl
../cfizz-check/bin/python -m pip check
```

## Control pileup memory

The cooltools TAD and O/E APA wrappers accept `batch_size`. By default,
mean and sum process up to 4,096 features at a time and target 32 MiB of
returned snippets. The native region matrices and worker processes use
additional memory. Smaller batches may increase I/O and CPU time. Means
count valid observations per pixel. An all-missing pixel has a missing mean
and a zero sum. Exact medians retain the entire stack. TAD output keeps its
even dimensions and APA keeps the central bin.

```python
from cfizz.io.cooler import open_cooler
from cfizz.viz.pileup import cooltools_tad_pileup

clr = open_cooler("sample.mcool", 10_000)
matrix = cooltools_tad_pileup(clr, boundaries, flank=300_000, batch_size=512)
```

The legacy raw APA path reads just the anchor rectangle. It spills windows
above 32 MiB to temporary storage to preserve the global percentile filter.
If strict trimming excludes every observation in a small or tied set, the
calculation uses the finite windows. The NPY boundary plot reads mapped
windows and skips incomplete edge windows.

For TAD O/E plots, select `method="mean"` to average snippets. The default
`method="sum"` adds them. Unbalanced O/E uses `count.avg`.

## Reuse and compare compartment calls

`process_compartment` validates the map path, group, size and timestamps,
reference or phasing track, effective views, solver settings, component count,
QC options and dependency versions. It also checks SHA-256 for the four
exported tables. Keep the parameters JSON beside them. Inspect
`result.attrs["compartment_cache_hit"]` to check reuse. Changing parameters
replaces that sample and resolution's exports. Use separate output directories
to retain several runs or to run concurrent jobs.

Pass `force_recompute=True` to rerun the solver. The independent GC cache
checks reference metadata and bin coordinates. Large input files are identified
by filesystem metadata. If an input was replaced while preserving its metadata,
refresh the GC cache too. `calculate_chromosome_data(load_only=True)` explicitly
trusts precomputed files.

Compare calls at the same resolution, assembly and bin coordinates. Use a
separate output directory for each replicate or rebalanced subsample.

```bash
python examples/5_4_compartment_stability.py rep1.tsv rep2.tsv
python examples/5_4_compartment_stability.py rep1.tsv atac.tsv --signal-column signal
```

For the second command, supply a held-out track with `chrom,start,end,signal`
columns, tab separated, and one row per reference bin. Keep missing values as
NaN. Use a track independent of phasing or component selection. The API
`cfizz.analyze.assess_compartment_stability` aligns by coordinates, rejects
duplicate or mismatched bins, retains the original sign and reports the number
of jointly usable bins. Weakly phased and unassigned calls do not count as
agreement. Read the paired fraction alongside correlation and agreement.
A subsample shares reads with its parent and measures depth sensitivity.
