# NumPy compatibility

See the [current installed-wheel checks](compatibility.md) for the tested NumPy 1.26.4 and 2.5.2 analysis builds. The earlier pairtools experiment below used a separate environment.

## NumPy 2 compatibility recheck (2026-11-16)

> 2026-11-18: upstream commits through `1bcee1c` (v0.2.0) were merged into this
> checkout. The compatibility findings below still apply; compartment defaults
> and sample-free filenames were kept locally. See
> [compartment_0.8.0.md](compartment_0.8.0.md).

Local validation used Python 3.12.15, cooler 0.12.1, custom cooltools 0.8.0,
rebuilt pairtools 1.1.3 and NumPy 2.5.2. All 27 cfizz tests also passed with
NumPy 1.26.4, including the existing production environment.

The recheck repairs Cooler URI/resolution handling, removes the obsolete
cooltools snipper monkey-patch, honors aggregation/weighting options in
multi-sample TAD O/E plots, and supports raw-count O/E through `count.avg`.

For TAD O/E plots, request `method="mean"` explicitly if averaging is intended.
The existing default `method="sum"` is now honored; the old O/E branch silently
averaged regardless of that option. Existing even-sized TAD output is preserved.

At 100 kb and 25 kb, compartment vectors and boundary pileup matrices match
between NumPy runtimes; the largest other numerical difference is 4.97e-14.
Both runtimes pass 24 workflow checks including table/figure output. The actual
preprocessing shell scripts passed a fixture BAM → pairs → balanced mcool run
at three resolutions, with identical retained records, pixels and weights.

These are local compatibility results. The experimental environments share
existing dependencies; the pairtools wheel still links to a local PySam
installation. Neither `environment.yml` nor version constraints alone reproduce
the tested binary builds. A clean, relocatable environment must be validated
before replacing the production NumPy installation.
