"""Exercise the pairtools and cooler pipelines with small, deterministic inputs."""

import gzip
from importlib.resources import files
import shutil
import subprocess

import pytest


SCRIPT = files("cfizz.preprocessing").joinpath("fastq2pairs.sh")
PAIRS2MCOOL_SCRIPT = files("cfizz.preprocessing").joinpath("pairs2mcool.sh")


@pytest.fixture
def pysam():
    missing = [tool for tool in ("bash", "pairtools", "samtools") if not shutil.which(tool)]
    if missing:
        pytest.skip(f"preprocessing requires {', '.join(missing)}")
    return pytest.importorskip("pysam")


def make_bam(pysam, path, include_unmapped):
    # Each case varies the intended filter inputs independently.
    cases = [
        ("minmax", 1000, 3000, (50, 600), (60, 60)),
        ("minmax_duplicate", 1000, 3000, (50, 600), (60, 60)),
        ("zz_reversed", 4000, -3000, (600, 50), (60, 60)),
        ("maxmin", 2000, 3000, (600, 50), (60, 60)),
        ("short_first", 3000, 3000, (49, 100), (60, 60)),
        ("short_second", 4000, 3000, (100, 49), (60, 60)),
        ("long_first", 5000, 3000, (601, 100), (60, 60)),
        ("long_second", 6000, 3000, (100, 601), (60, 60)),
        ("microc_distance", 7000, 700, (100, 100), (60, 60)),
        ("near", 8000, 400, (100, 100), (60, 60)),
        ("hic_mapq", 9000, 3000, (100, 100), (60, 15)),
        ("low_mapq", 10000, 3000, (100, 100), (5, 60)),
        ("trans_equal", 11000, 0, (100, 100), (60, 60)),
        ("trans_low_mapq", 12000, 0, (100, 100), (60, 5)),
        ("trans_short", 13000, 0, (49, 100), (60, 60)),
        ("cis_500", 14000, 500, (100, 100), (60, 60)),
        ("cis_2000", 15000, 2000, (100, 100), (60, 60)),
    ]
    if include_unmapped:
        cases.append(("unmapped", -1, 0, (100, 100), (0, 0)))

    expected = {}
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": c, "LN": 20000} for c in ("chr1", "chr2")]}
    with pysam.AlignmentFile(path, "wb", header=header) as bam:
        for name, start, distance, lengths, mapqs in cases:
            positions = (start, start + distance)
            for mate, (length, position, mapq) in enumerate(zip(lengths, positions, mapqs)):
                read = pysam.AlignedSegment()
                read.query_name = name
                sequence = (("ACGT", "TGCA")[mate] * length)[:length]
                quality = (("HIJK", "JKLM")[mate] * length)[:length]
                read.query_sequence = sequence
                read.query_qualities = pysam.qualitystring_to_array(quality)
                read.flag = (65, 129)[mate]
                if position < 0:
                    read.flag |= 12
                else:
                    references = (0, int(name.startswith("trans_")))
                    read.reference_id = references[mate]
                    read.next_reference_id = references[1 - mate]
                    read.reference_start = position
                    read.next_reference_start = positions[1 - mate]
                    read.cigarstring = f"{length}M"
                read.mapping_quality = mapq
                bam.write(read)
                expected[name, mate == 0] = (sequence, quality)
    return expected


def read_pairs(path):
    with gzip.open(path, "rt") as handle:
        columns = next(line.split()[1:] for line in handle if line.startswith("#columns:"))
        rows = {}
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            assert len(fields) == len(columns), path
            row = dict(zip(columns, fields))
            assert row["readID"] not in rows, path
            rows[row["readID"]] = row
    return columns, rows


def check_outputs(directory, pysam, technology, expected):
    groups = {
        name: read_pairs(directory / f"sample.{name}.pairs.gz")[1]
        for name in ("nodups", "dups", "unmapped")
    }
    duplicate_candidates = {"minmax", "minmax_duplicate", "zz_reversed"}
    duplicates = set(groups["dups"])
    unique = set(groups["nodups"])
    unmapped = {"unmapped"} if ("unmapped", True) in expected else set()
    assert len(duplicates) == 2
    assert duplicates <= duplicate_candidates
    assert {row["pair_type"] for row in groups["dups"].values()} == {"DD"}
    assert unique == {name for name, _ in expected} - duplicates - unmapped
    assert set(groups["unmapped"]) == unmapped

    for partition, pairs in groups.items():
        with pysam.AlignmentFile(directory / f"sample.{partition}.bam", "rb") as bam:
            reads = list(bam.fetch(until_eof=True))
        assert len(reads) == 2 * len(pairs)
        assert all(read.is_read1 != read.is_read2 for read in reads)
        assert {
            (read.query_name, read.is_read1): (read.query_sequence, read.qual) for read in reads
        } == {key: bases for key, bases in expected.items() if key[0] in pairs}

    selected_columns, selected = read_pairs(directory / "sample.nodups.UU.pairs.gz")
    survivor = duplicate_candidates - duplicates
    if technology == "microc":
        assert {"read_len1", "read_len2"} <= set(selected_columns)
        assert set(selected) == survivor | {"maxmin", "microc_distance", "cis_2000", "trans_equal"}
        for name, row in selected.items():
            first = name != "zz_reversed"
            assert (int(row["read_len1"]), int(row["read_len2"])) == (
                len(expected[name, first][0]), len(expected[name, not first][0])
            )
    else:
        assert set(selected) == survivor | {
            "maxmin", "short_first", "short_second", "long_first", "long_second", "hic_mapq",
            "trans_equal", "trans_short",
        }


def make_legacy_outputs(directory, pysam):
    # Legacy parse dropped the SAM fields and only emitted mapq columns.
    for path in directory.glob("*.pairs.gz"):
        columns, rows = read_pairs(path)
        columns = [
            column for column in columns
            if column not in {"sam1", "sam2", "read_len1", "read_len2"}
        ]
        with gzip.open(path, "wt") as handle:
            handle.write("## pairs format v1.0.0\n#columns: " + " ".join(columns) + "\n")
            if path.name != "sample.nodups.UU.pairs.gz":
                for row in rows.values():
                    handle.write("\t".join(row[column] for column in columns) + "\n")

    with pysam.AlignmentFile(directory / "sample.bam", "rb") as bam:
        header = bam.header.to_dict()
    for path in directory.glob("sample.*.bam"):
        with pysam.AlignmentFile(path, "wb", header=header):
            pass


@pytest.mark.parametrize("technology", ["hic", "microc"])
def test_preprocessing_from_bam(tmp_path, pysam, technology):
    data = tmp_path / "input"
    output = tmp_path / "output"
    directory = output / "sample/pairtools"
    directory.mkdir(parents=True)
    # Existing placeholders let fastq2pairs resume after fastp and alignment.
    for fastq_dir in (data / "sample", output / "sample/rawdata/sample"):
        fastq_dir.mkdir(parents=True)
        for mate in (1, 2):
            with gzip.open(fastq_dir / f"sample_R{mate}.fq.gz", "wt") as handle:
                handle.write("@fixture\nACGT\n+\nIIII\n")
    reference = tmp_path / "reference"
    reference.with_suffix(".amb").touch()
    chrom_sizes = tmp_path / "chrom.sizes"
    chrom_sizes.write_text("chr1\t20000\nchr2\t20000\n")
    expected = make_bam(pysam, directory / "sample.bam", include_unmapped=technology == "microc")

    command = [
        "bash", str(SCRIPT), "--samples", "sample", "--data-dir", str(data),
        "--output-root", str(output), "--bwa-index", str(reference), "--chrom-sizes",
        str(chrom_sizes), "--tech-type", technology, "--nproc", "1", "--mem-sort", "64M",
    ]

    def run_pipeline(mode=technology):
        command[command.index("--tech-type") + 1] = mode
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=120)
        assert result.returncode == 0, result.stdout
        assert "divide by zero" not in result.stdout

    run_pipeline()
    check_outputs(directory, pysam, technology, expected)
    if technology == "microc":
        make_legacy_outputs(directory, pysam)
        run_pipeline()
        check_outputs(directory, pysam, technology, expected)
        for name in ("sample.pairs.gz", "sample.sorted.pairs.gz"):
            columns, _ = read_pairs(directory / name)
            assert {"sam1", "sam2", "read_len1", "read_len2"} <= set(columns)
        for other in ("hic", "microc"):
            run_pipeline(other)
            check_outputs(directory, pysam, other, expected)
    else:
        # An empty unmapped partition is a valid completed output.
        timestamps = {path: path.stat().st_mtime_ns for path in directory.iterdir()}
        run_pipeline()
        assert {path: path.stat().st_mtime_ns for path in directory.iterdir()} == timestamps
        selected = directory / "sample.nodups.UU.pairs.gz"
        selected.write_bytes(selected.read_bytes()[:-8])
        run_pipeline()
        check_outputs(directory, pysam, technology, expected)
        parsed = directory / "sample.pairs.gz"
        with gzip.open(parsed, "rt") as handle:
            legacy = handle.read().replace("#shape: upper triangle", "#shape: whole matrix")
        with gzip.open(parsed, "wt") as handle:
            handle.write(legacy)
        run_pipeline()
        with gzip.open(parsed, "rt") as handle:
            assert "#shape: upper triangle" in handle.read()
        check_outputs(directory, pysam, technology, expected)


def test_pairs2mcool_rebuilds_changed_resolutions(tmp_path):
    missing = [tool for tool in ("bash", "cooler") if not shutil.which(tool)]
    if missing:
        pytest.skip(f"pairs2mcool requires {', '.join(missing)}")
    cooler = pytest.importorskip("cooler")

    output = tmp_path / "output"
    sample = output / "sample"
    pairtools = sample / "pairtools"
    pairtools.mkdir(parents=True)
    chrom_sizes = tmp_path / "chrom.sizes"
    chrom_sizes.write_text("chr1\t64000\n")
    with gzip.open(pairtools / "sample.nodups.UU.pairs.gz", "wt") as handle:
        handle.write("## pairs format v1.0.0\n#columns: readID chr1 pos1 chr2 pos2\n")
        for left in range(64):
            for right in range(left + 1, 64):
                handle.write(f"{left}-{right}\tchr1\t{1000 * left + 1}\tchr1\t{1000 * right + 1}\n")

    command = [
        "bash", str(PAIRS2MCOOL_SCRIPT), "--samples", "sample", "--output-root", str(output),
        "--chrom-sizes", str(chrom_sizes), "--base-resolution", "1000", "--nproc", "1",
    ]
    base = sample / "sample_1000.cool"
    multi = sample / "sample_1000.mcool"

    def run_pipeline(resolutions, succeed=True):
        result = subprocess.run(command + ["--resolutions", resolutions], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=120)
        assert (result.returncode == 0) == succeed, result.stdout

    def check_layers(resolutions):
        layers = cooler.fileops.list_coolers(str(multi))
        assert set(layers) == {f"/resolutions/{resolution}" for resolution in resolutions}
        assert all("weight" in cooler.Cooler(f"{multi}::{layer}").bins().columns for layer in layers)

    run_pipeline("2000,4000")
    check_layers({1000, 2000, 4000})
    timestamps = {path: path.stat().st_mtime_ns for path in (base, multi)}

    run_pipeline("4000, +002000,2000,1000")
    assert {path: path.stat().st_mtime_ns for path in (base, multi)} == timestamps

    import h5py
    with h5py.File(multi, "r+") as h5:
        h5["resolutions/2000/bins/weight"].attrs["converged"] = False
    run_pipeline("2000,4000")
    with h5py.File(multi) as h5:
        assert h5["resolutions/2000/bins/weight"].attrs["converged"]

    run_pipeline("2000")
    check_layers({1000, 2000})
    assert base.stat().st_mtime_ns == timestamps[base]

    balanced = multi.read_bytes()
    run_pipeline("2000,", succeed=False)
    assert multi.read_bytes() == balanced
    assert not list(sample.glob(".pairs2mcool.*"))

    run_pipeline("B")
    check_layers({1000})
    assert base.stat().st_mtime_ns == timestamps[base]


@pytest.mark.parametrize("script", [SCRIPT, PAIRS2MCOOL_SCRIPT])
def test_preprocessing_rejects_colliding_outputs(script):
    for args, expected in [
        (["sample", "sample"], "不能重复"),
        (["sample/.."], "无效样本"),
        (["sample", "--max-parallel", "0"], "正整数"),
    ]:
        result = subprocess.run(
            ["bash", str(script), "--samples", *args], capture_output=True, text=True, timeout=10
        )
        assert result.returncode != 0
        assert expected in result.stderr
