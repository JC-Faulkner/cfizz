# Hi-C and Micro-C preprocessing

[简体中文](README.zh-CN.md)

These optional scripts convert paired FASTQ reads to a balanced, multi-resolution `.mcool`. You can also analyze existing `.mcool` files from workflows such as HiC-Pro, distiller or 4DN.

## Usage

All commands below assume you are in the repository root.

### Step 1 — FASTQ → filtered pairs

```bash
bash src/cfizz/preprocessing/fastq2pairs.sh \
    --samples sampleA sampleB \
    --data-dir /data/fastq \
    --output-root /out \
    --bwa-index /ref/hg38.fa \
    --chrom-sizes /ref/hg38.chrom.sizes \
    --assembly hg38 \
    --tech-type hic \
    --nproc 16
```

Expected input per sample:

```text
/data/fastq/sampleA/sampleA_R1.fq.gz
/data/fastq/sampleA/sampleA_R2.fq.gz
```

Outputs:

```text
/out/sampleA/rawdata/sampleA/sampleA_R{1,2}.fq.gz      # fastp-trimmed reads
/out/sampleA/pairtools/sampleA.bam                      # bwa-mem2 alignment
/out/sampleA/pairtools/sampleA.pairs.gz                 # parsed pairs with SAM columns
/out/sampleA/pairtools/sampleA.sorted.pairs.gz          # sorted pairs with SAM columns
/out/sampleA/pairtools/sampleA.{nodups,unmapped,dups}.pairs.gz  # split pairs partitions
/out/sampleA/pairtools/sampleA.{nodups,unmapped,dups}.bam       # split BAM partitions
/out/sampleA/pairtools/sampleA.nodups.UU.pairs.gz       # pairtools select (final)
/out/sampleA/pairtools/sampleA.{stats,dedup.stats,select.stats}  # three stats files
```

### Step 2 — pairs → balanced `.mcool`

```bash
bash src/cfizz/preprocessing/pairs2mcool.sh \
    --samples sampleA sampleB \
    --output-root /out \
    --chrom-sizes /ref/hg38.chrom.sizes \
    --base-resolution 1000 \
    --resolutions "5000,10000,25000,50000,100000,250000,500000,1000000" \
    --nproc 8
```

Input (produced by Step 1):

```text
/out/sampleA/pairtools/sampleA.nodups.UU.pairs.gz
```

Outputs:

```text
/out/sampleA/sampleA_1000.cool    # 1 kb base-resolution .cool
/out/sampleA/sampleA_1000.mcool   # multi-resolution balanced .mcool (standard cfizz input)
```

### Step 3 — processing yield (optional, QC)

```bash
# Tab-separated standard output
python3 src/cfizz/preprocessing/stats.py \
    --pairtools-root /out \
    --samples sampleA sampleB \
    --display-names "WT" "KO"

# Human-readable standard output and saved text and TSV tables
python3 src/cfizz/preprocessing/stats.py \
    --pairtools-root /out \
    --samples sampleA sampleB \
    --display-names "WT" "KO" \
    --no-ppt \
    --output /out/processing_stats.txt
```

## Parameters

### `fastq2pairs.sh`

| Flag | Required | Default | Description |
|---|---|---|---|
| `--samples` | ✅ | - | space-separated sample IDs |
| `--data-dir` | ✅ | - | root containing `<sample_id>/<sample_id>_R{1,2}.fq.gz` |
| `--output-root` | ✅ | - | output root; creates `<output-root>/<sample_id>/` |
| `--bwa-index` | ✅ | - | BWA-MEM2 index prefix, e.g. `/ref/hg38.fa` for `/ref/hg38.fa.amb` and related files |
| `--chrom-sizes` | ✅ | - | chromosome sizes file |
| `--assembly` | | `hg38` | assembly name |
| `--tech-type` | | `hic` | `hic` or `microc`; controls the pairtools select condition |
| `--nproc` | | `8` | CPU threads |
| `--mem-sort` | | `100G` | memory for pairtools sort |
| `--fastp-extra` | | empty | extra fastp arguments, one token per `--fastp-extra=TOKEN` |
| `--max-parallel` | | `1` | number of samples processed concurrently (use with care) |
| `--overwrite` / `--no-skip` | | off | rerun all stages, including after changing trimming or alignment options |

### `pairs2mcool.sh`

| Flag | Required | Default | Description |
|---|---|---|---|
| `--samples` | ✅ | - | space-separated sample IDs |
| `--output-root` | ✅ | - | output root; should match `fastq2pairs.sh` |
| `--chrom-sizes` | ✅ | - | chromosome sizes file |
| `--base-resolution` | | `1000` | base resolution (1 kb) |
| `--resolutions` | | `5000,10000,25000,50000,100000,250000,500000,1000000` | comma-separated resolution levels |
| `--nproc` | | `8` | threads for balancing |
| `--max-parallel` | | `1` | number of samples processed concurrently |
| `--overwrite` / `--no-skip` | | off | rebuild both matrices |

### `stats.py`

| Flag | Required | Default | Description |
|---|---|---|---|
| `--pairtools-root` | ✅ | - | root containing `<sample_id>/pairtools/` |
| `--samples` | ✅ | - | sample IDs (space-separated) |
| `--display-names` | | same as samples | display names aligned with `--samples` |
| `--output` | | no file | save a readable `.txt` with summary and a same-stem `.tsv` |
| `--ppt` / `--no-ppt` | | `--ppt` | choose tab-separated standard output or a readable table with summary |

## Behavior details

### `fastq2pairs.sh` pipeline

```text
6 steps:
  1. fastp             QC + adapter trimming
  2. bwa-mem2 + samtools view   FASTQ → BAM
  3. pairtools parse   BAM → pairs.gz with SAM columns
  4. pairtools sort    sort by (chrom1, chrom2, pos1, pos2)
  5. pairtools dedup and split   separate nodups / unmapped / dups into pairs and BAM files
  6. pairtools select  filter by hic/microc condition + pairtools stats
```

Each sample's cleaned-read directory receives `fastp.json` and `fastp.html`. Use custom report paths only for a single sample. Parsing preserves SAM sequences and qualities and orders both ends by chromosome and coordinate before deduplication.

| Assay | MAPQ per end | Cis separation | Length per read |
|---|---|---|---|
| Hi-C | ≥ 10 | > 2,000 bp | Any |
| Micro-C | ≥ 20 | > 500 bp | 50–600 bp inclusive |

Trans contacts have no distance cutoff. Missing columns, unordered legacy pairs or a change of assay or assembly name trigger reparsing. Use `--overwrite` after changing the reference index or QC options. A failed sample makes a parallel run exit with a nonzero status.

### `pairs2mcool.sh` pipeline

`cooler cload pairs` creates the base-resolution `.cool`. `cooler zoomify` creates the multi-resolution matrix and `cooler balance` balances each layer.

Newer filtered pairs or chromosome sizes trigger a rebuild of both matrices. A newer base `.cool` triggers a rebuild of its `.mcool`. For an explicit list of numeric resolutions, the script reuses an up-to-date `.mcool` when its converged layers match the requested list plus the base resolution. Cooler progression syntax such as `B` runs `zoomify` again. A layer that fails to converge or lacks usable weights stops the run before any existing matrix is replaced.

### `stats.py` 3-step yield table

| Step | Stats file | Input pairs | Output pairs | Description |
|---|---|---|---|---|
| 1. `pairtools parse` | `<sample_id>.dedup.stats` (`total_mapped`) | total pairs | pairs mapped on both sides | mapping rate + one-side + unmapped fractions |
| 2. `pairtools dedup` | `<sample_id>.dedup.stats` | total_mapped | total_nodups | duplicate rate |
| 3. `pairtools select` | `<sample_id>.select.stats` | total_nodups | final | final retention + cumulative yield |

The summary block reports, per sample: raw total pairs / final high-quality pairs / overall yield.

## Dependencies

| Tool | Channel | Used for |
|---|---|---|
| fastp | bioconda | read QC and trimming |
| bwa-mem2 | bioconda | alignment |
| samtools | bioconda | BAM conversion and validation |
| pairtools | 1.2.0 (local) | pairs processing |
| cooler 0.12.1 | bioconda | matrix generation and balancing |
| Python ≥ 3.9 | - | Step 3 `stats.py` |

Install the local pairtools build after creating the environment. [Installation guide](../../../README.md#installation)

## Notes

Keep `--max-parallel` at 1 if memory is limited. Alignment and pair sorting can use substantial RAM per sample.
