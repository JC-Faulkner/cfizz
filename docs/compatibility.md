# Testing and using the local cfizz build

## Verify installed wheels on Linux x86-64

Run these commands in the cfizz checkout with Python 3.12, Git and a C compiler.
The driver uses temporary environments and leaves the active environment alone.

```bash
git clone https://github.com/JC-Faulkner/cooltools.git ../cooltools-test
git -C ../cooltools-test checkout --detach 6ccc2991faa20d209cd8b48a753713c6d9e0449c
python3.12 ci/check_compatibility.py ../cooltools-test --wheel-dir ../cfizz-wheels
```

The pinned custom cooltools source builds with NumPy 2 headers and Cython 3.
The driver compiles it with NumPy 2.5.2 and Cython 3.3.0 without patching the
source. The runtime range is `numpy>=1.26,<3`. The [workflow](../.github/workflows/compatibility.yml)
installs the same two wheels with NumPy 1.26.4 and 2.5.2 separately, runs
`pip check`, checks the imported package and extension locations, and runs
the cfizz tests. The two wheels are exported only after both runs pass.

To reproduce one of the tested analysis environments with those wheels, use a
fresh Python 3.12 environment. Choose one NumPy version.

```bash
python3.12 -m venv ../cfizz-check
../cfizz-check/bin/python -m pip install -r ci/requirements-py312.txt numpy==1.26.4 ../cfizz-wheels/*.whl
../cfizz-check/bin/python -m pip check
```

The wheels contain a local cooltools build under version 0.8.0. Keep them
separate from the original NumPy 1.x build. Only the listed versions were
tested. The check covers cfizz analysis, plotting and the optional pyHICCUPS
caller. FASTQ preprocessing, pairtools, system binaries and a complete conda
solve are outside its scope.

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

## Earlier preprocessing check

On 2026-11-16, a separate Python 3.12 experiment compared NumPy 1.26.4 and
2.5.2 with cooler 0.12.1, cooltools 0.8.0 and a rebuilt pairtools 1.1.3.
The 100 kb and 25 kb compartment vectors and boundary pileups agreed. The
largest other numerical difference was 4.97e-14 across 24 workflow checks.
The BAM-to-pairs-to-balanced-mcool fixture produced identical retained records,
pixels and weights at three resolutions.

That pairtools wheel linked to a local PySam installation. Rebuilding the
analysis wheels above does not reproduce that preprocessing environment.

For TAD O/E plots, select `method="mean"` to average snippets. The default
`method="sum"` adds them. Unbalanced O/E uses `count.avg`.
