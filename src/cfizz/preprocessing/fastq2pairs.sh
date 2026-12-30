#!/bin/bash
# FASTQ → 分区 BAM、筛选后的 pairs 和统计表。

set -euo pipefail

# ==================== 默认值 ====================
ASSEMBLY="hg38"
TECH_TYPE="hic"
NPROC=8
MEM_SORT="100G"
FASTP_EXTRA=()
OVERWRITE=0
MAX_PARALLEL=1

SAMPLES=()
DATA_DIR=""
OUTPUT_ROOT=""
BWA_IDX_PATH=""
SPCS_PATH=""

# ==================== usage ====================
usage() {
    cat <<'EOF'
fastq2pairs.sh — FASTQ -> 高质量 pairs 的 6 步流水线

用法:
    bash cfizz/preprocessing/fastq2pairs.sh --samples <S1> [S2 ...] \
        --data-dir <DIR> --output-root <DIR> \
        --bwa-index <PREFIX> --chrom-sizes <FILE> \
        [--assembly hg38] [--tech-type hic|microc] \
        [--nproc N] [--mem-sort 100G] [--fastp-extra=TOKEN ...] \
        [--max-parallel N] [--overwrite] [--no-skip]

必填参数:
    --samples         空格分隔的样本 ID 列表
    --data-dir        包含 <sample_id>/<sample_id>_R{1,2}.fq.gz 的根目录
    --output-root     输出根目录,会创建 <output-root>/<sample_id>/ 子目录
    --bwa-index       BWA-MEM2 索引前缀(如 /ref/hg38.fa)
    --chrom-sizes     染色体大小文件

可选参数:
    --assembly        装配名(默认 hg38)
    --tech-type       hic 或 microc(默认 hic)
    --nproc           CPU 线程数(默认 8)
    --mem-sort        pairtools sort 内存(默认 100G)
    --fastp-extra     每个参数或值单独指定，如 --fastp-extra=--length_required --fastp-extra=50
    --max-parallel    同时处理的样本数(默认 1,bwa-mem2+sort 吃内存)
    --overwrite       已存在产物也覆盖
    --no-skip         同 --overwrite(语义别名)
    -h, --help        显示此帮助

行为说明:
    1. 6 步流水线:fastp -> bwa-mem2+samtools view -> pairtools parse
                  -> pairtools sort -> pairtools dedup -> pairtools select+stats
    2. 默认复用已有产物并重新生成不兼容的 pairs 文件
    3. fastp 默认将 JSON 和 HTML 报告写入各样本的清洗目录
EOF
}

# ==================== 长选项解析 ====================
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --samples)
                shift
                while [[ $# -gt 0 && "${1:0:2}" != "--" ]]; do
                    SAMPLES+=("$1")
                    shift
                done
                ;;
            --samples=*)
                SAMPLES+=("${1#*=}")
                shift
                ;;
            --data-dir)
                DATA_DIR="$2"; shift 2 ;;
            --data-dir=*)
                DATA_DIR="${1#*=}"; shift ;;
            --output-root)
                OUTPUT_ROOT="$2"; shift 2 ;;
            --output-root=*)
                OUTPUT_ROOT="${1#*=}"; shift ;;
            --bwa-index)
                BWA_IDX_PATH="$2"; shift 2 ;;
            --bwa-index=*)
                BWA_IDX_PATH="${1#*=}"; shift ;;
            --chrom-sizes)
                SPCS_PATH="$2"; shift 2 ;;
            --chrom-sizes=*)
                SPCS_PATH="${1#*=}"; shift ;;
            --assembly)
                ASSEMBLY="$2"; shift 2 ;;
            --assembly=*)
                ASSEMBLY="${1#*=}"; shift ;;
            --tech-type)
                TECH_TYPE="$2"; shift 2 ;;
            --tech-type=*)
                TECH_TYPE="${1#*=}"; shift ;;
            --nproc)
                NPROC="$2"; shift 2 ;;
            --nproc=*)
                NPROC="${1#*=}"; shift ;;
            --mem-sort)
                MEM_SORT="$2"; shift 2 ;;
            --mem-sort=*)
                MEM_SORT="${1#*=}"; shift ;;
            --fastp-extra)
                shift
                while [[ $# -gt 0 && "${1:0:2}" != "--" ]]; do
                    FASTP_EXTRA+=("$1")
                    shift
                done
                ;;
            --fastp-extra=*)
                # 单 token 的扩展参数(空格分隔多个用 --fastp-extra 多次给)
                FASTP_EXTRA+=("${1#*=}")
                shift
                ;;
            --max-parallel)
                MAX_PARALLEL="$2"; shift 2 ;;
            --max-parallel=*)
                MAX_PARALLEL="${1#*=}"; shift ;;
            --overwrite|--no-skip)
                OVERWRITE=1; shift ;;
            -h|--help)
                usage; exit 0 ;;
            *)
                echo "未知 flag: $1" >&2
                echo "使用 --help 查看用法" >&2
                exit 1 ;;
        esac
    done
}

parse_args "$@"

# ==================== 必填校验 ====================
if [[ ${#SAMPLES[@]} -eq 0 ]]; then
    echo "错误: 必须通过 --samples 指定至少一个样本" >&2
    exit 1
fi
for sample in "${SAMPLES[@]}"; do
    case "$sample" in
        ''|.|..|*/*|*$'\n'*) echo "错误: 无效样本 ID: $sample" >&2; exit 1 ;;
    esac
done
if [[ -n "$(printf '%s\n' "${SAMPLES[@]}" | LC_ALL=C sort | LC_ALL=C uniq -d)" ]]; then
    echo "错误: 样本 ID 不能重复" >&2
    exit 1
fi
if [[ ! "$NPROC" =~ ^[1-9][0-9]*$ || ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo "错误: --nproc 和 --max-parallel 必须是正整数" >&2
    exit 1
fi
if [[ -z "$DATA_DIR" ]]; then
    echo "错误: 必须通过 --data-dir 指定数据目录" >&2
    exit 1
fi
if [[ -z "$OUTPUT_ROOT" ]]; then
    echo "错误: 必须通过 --output-root 指定输出根目录" >&2
    exit 1
fi
if [[ -z "$BWA_IDX_PATH" ]]; then
    echo "错误: 必须通过 --bwa-index 指定 BWA-MEM2 索引前缀" >&2
    exit 1
fi
if [[ -z "$SPCS_PATH" ]]; then
    echo "错误: 必须通过 --chrom-sizes 指定染色体大小文件" >&2
    exit 1
fi

# ==================== 静态检查 ====================
if [[ ! -f "$SPCS_PATH" ]]; then
    echo "错误: 找不到染色体大小文件: $SPCS_PATH" >&2
    exit 1
fi
if [[ ! -f "${BWA_IDX_PATH}.amb" ]]; then
    echo "错误: 找不到 BWA-MEM2 索引文件: ${BWA_IDX_PATH}.amb" >&2
    exit 1
fi

# ==================== 根据技术类型设置 select condition ====================
ADD_COLUMNS="mapq"
SELECT_COLUMNS=(mapq1 mapq2)
SELECT_TYPES=()
case "$TECH_TYPE" in
    hic)
        SELECT_CONDITION="mapq1 >= 10 and mapq2 >= 10 and chrom1 != '!' and chrom2 != '!' and (chrom1 != chrom2 or abs(pos2 - pos1) > 2000)"
        ;;
    microc)
        ADD_COLUMNS="mapq,read_len"
        SELECT_COLUMNS+=(read_len1 read_len2)
        SELECT_TYPES=(-t read_len1 int -t read_len2 int)
        SELECT_CONDITION="mapq1 >= 20 and mapq2 >= 20 and chrom1 != '!' and chrom2 != '!' and (chrom1 != chrom2 or abs(pos2 - pos1) > 500) and 50 <= read_len1 <= 600 and 50 <= read_len2 <= 600"
        ;;
    *)
        echo "错误: 未知 --tech-type: $TECH_TYPE(支持 hic / microc)" >&2
        exit 1
        ;;
esac

FASTP_JSON=1
FASTP_HTML=1
for arg in "${FASTP_EXTRA[@]}"; do
    case "$arg" in
        -j|--json|--json=*) FASTP_JSON=0 ;;
        -h|--html|--html=*) FASTP_HTML=0 ;;
    esac
done
if (( ${#SAMPLES[@]} > 1 && (! FASTP_JSON || ! FASTP_HTML) )); then
    echo "错误: 自定义 fastp 报告路径时请每次指定一个样本，以免报告互相覆盖" >&2
    exit 1
fi

# ==================== 横幅 ====================
echo "=========================================="
echo "Hi-C 数据处理:从 FASTQ 到高质量 pairs"
echo "物种:        $ASSEMBLY"
echo "技术类型:    $TECH_TYPE"
echo "数据目录:    $DATA_DIR"
echo "输出根目录:  $OUTPUT_ROOT"
echo "CPU 线程数:  $NPROC"
echo "样本列表:    ${SAMPLES[*]}"
echo "并发样本数:  $MAX_PARALLEL"
echo "=========================================="
echo ""

# ==================== skip 检查辅助 ====================
# 强制重跑，或检查产物是否缺失、为空、早于任一输入。
should_run() {
    local outfile="$1" input
    shift
    if [[ "$OVERWRITE" -eq 1 || ! -f "$outfile" || ! -s "$outfile" ]]; then
        return 0
    fi
    for input in "$@"; do
        if [[ "$input" -nt "$outfile" ]]; then
            return 0
        fi
    done
    return 1
}

# 只读取表头。awk 提前退出时，gzip 可能收到 SIGPIPE。
matches_pairs_columns() {
    local path="$1" header column
    shift
    [[ -s "$path" ]] || return 1
    header=$(
        set +o pipefail
        gzip -dc -- "$path" 2>/dev/null | awk -v assembly="$ASSEMBLY" '
            $0 == "#shape: upper triangle" { upper=1 }
            $0 == "#genome_assembly: " assembly { aligned=1 }
            /^#columns:/ { if (upper && aligned) print; exit }
            /^[^#]/ { exit }
        '
    )
    header=" ${header#*:} "
    # 当前脚本只在 Micro-C 中写入读长列，以便切换技术类型时识别已有产物。
    if [[ "$TECH_TYPE" == hic && ( "$header" == *" read_len1 "* || "$header" == *" read_len2 "* ) ]]; then
        return 1
    fi
    for column in "$@"; do
        [[ "$header" == *" $column "* ]] || return 1
    done
}

dedup_outputs_are_current() {
    local prefix="$1" partition pairs bam
    [[ -s "$prefix.dedup.stats" && ! "$prefix.sorted.pairs.gz" -nt "$prefix.dedup.stats" ]] || return 1
    for partition in nodups unmapped dups; do
        pairs="$prefix.$partition.pairs.gz"
        bam="$prefix.$partition.bam"
        [[ ! "$prefix.sorted.pairs.gz" -nt "$pairs" && ! "$prefix.sorted.pairs.gz" -nt "$bam" ]] || return 1
        matches_pairs_columns "$pairs" "${SELECT_COLUMNS[@]}" || return 1
        samtools quickcheck "$bam" || return 1
    done
}

dedup_and_split() {
    local prefix="$1" staged="$2" partition fd inherited_fd pid
    local -a split_fds=() split_pids=()
    local failed=0
    for partition in nodups unmapped dups; do
        exec {fd}> >(
            # 后启动的 split 不应持有其他分区的写端，否则对方收不到 EOF。
            for inherited_fd in "${split_fds[@]}"; do
                exec {inherited_fd}>&-
            done
            pairtools split --output-pairs "$staged.$partition.pairs.gz" --output-sam - \
                | samtools view -b -o "$staged.$partition.bam" -
        )
        split_fds+=("$fd")
        split_pids+=("$!")
    done

    if ! pairtools dedup \
        -p "$NPROC" --max-mismatch 3 --mark-dups \
        --output "/dev/fd/${split_fds[0]}" \
        --output-unmapped "/dev/fd/${split_fds[1]}" \
        --output-dups "/dev/fd/${split_fds[2]}" \
        --output-stats "$staged.dedup.stats" "$prefix.sorted.pairs.gz"; then
        failed=1
    fi
    for fd in "${split_fds[@]}"; do
        exec {fd}>&-
    done
    for pid in "${split_pids[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
    if (( failed )); then
        echo "错误: pairtools dedup 或 split 未完成: $prefix" >&2
        return 1
    fi

    for partition in nodups unmapped dups; do
        gzip -t -- "$staged.$partition.pairs.gz"
        samtools quickcheck "$staged.$partition.bam"
    done
    for partition in nodups unmapped dups; do
        mv -f -- "$staged.$partition.pairs.gz" "$staged.$partition.bam" "${prefix%/*}/"
    done
    mv -f -- "$staged.dedup.stats" "$prefix.dedup.stats"
}

# ==================== 单样本处理函数 ====================
process_sample() (
    local SAMPLE_ID="$1"

    echo "=========================================="
    echo "开始处理: $SAMPLE_ID"
    echo "=========================================="

    # 检查 FASTQ 文件
    local raw_prefix="${DATA_DIR}/${SAMPLE_ID}/${SAMPLE_ID}"
    local raw_r1="${raw_prefix}_R1.fq.gz" raw_r2="${raw_prefix}_R2.fq.gz"
    if [[ ! -f "$raw_r1" || ! -s "$raw_r1" || ! -f "$raw_r2" || ! -s "$raw_r2" ]]; then
        echo "错误: FASTQ 文件缺失或为空" >&2
        echo "  期望: $raw_r1" >&2
        echo "  期望: $raw_r2" >&2
        return 1
    fi

    # 创建输出目录
    local OUTPUT_DIR="${OUTPUT_ROOT}/${SAMPLE_ID}"
    local clean_dir="${OUTPUT_DIR}/rawdata/${SAMPLE_ID}"
    local clean_r1="$clean_dir/${SAMPLE_ID}_R1.fq.gz" clean_r2="$clean_dir/${SAMPLE_ID}_R2.fq.gz"
    mkdir -p "$clean_dir" "${OUTPUT_DIR}/pairtools"
    local prefix="${OUTPUT_DIR}/pairtools/${SAMPLE_ID}"
    local workdir staged
    workdir=$(mktemp -d "${OUTPUT_DIR}/pairtools/.fastq2pairs.XXXXXXXX")
    trap 'rm -rf -- "$workdir"' EXIT
    staged="$workdir/$SAMPLE_ID"

    echo "[$(date +"%Y-%m-%d %H:%M:%S")] 开始处理样本: $SAMPLE_ID"

    # ---------- Step 1: 质量控制 (fastp) ----------
    echo "Step 1: 质量控制 (fastp)..."
    if should_run "$clean_r1" "$raw_r1" "$raw_r2" || should_run "$clean_r2" "$raw_r1" "$raw_r2"; then
        local -a reports=()
        if (( FASTP_JSON )); then reports+=(--json "$workdir/fastp.json"); fi
        if (( FASTP_HTML )); then reports+=(--html "$workdir/fastp.html"); fi
        fastp \
            -g \
            --detect_adapter_for_pe \
            -w "${NPROC}" \
            -i "$raw_r1" \
            -I "$raw_r2" \
            -o "${staged}_R1.fq.gz" \
            -O "${staged}_R2.fq.gz" \
            "${reports[@]}" \
            "${FASTP_EXTRA[@]}"
        if [[ ! -s "${staged}_R1.fq.gz" || ! -s "${staged}_R2.fq.gz" ]]; then
            echo "错误: fastp 未生成非空的 FASTQ 文件: $SAMPLE_ID" >&2
            return 1
        fi
        if (( FASTP_JSON )); then mv -f -- "$workdir/fastp.json" "$clean_dir/"; fi
        if (( FASTP_HTML )); then mv -f -- "$workdir/fastp.html" "$clean_dir/"; fi
        mv -f -- "${staged}_R1.fq.gz" "${staged}_R2.fq.gz" "$clean_dir/"
        echo "Step 1 完成"
    else
        echo "质量控制文件已存在,跳过"
    fi
    echo ""

    # ---------- Step 2: BWA-MEM2 比对 ----------
    echo "Step 2: BWA-MEM2 比对..."
    if should_run "$prefix.bam" "$clean_r1" "$clean_r2" || ! samtools quickcheck "$prefix.bam"; then
        bwa-mem2 mem \
            -t "${NPROC}" \
            -SP \
            "${BWA_IDX_PATH}" \
            "$clean_r1" \
            "$clean_r2" \
            | samtools view -@ "${NPROC}" -bS > "$staged.bam"
        samtools quickcheck "$staged.bam"
        mv -f -- "$staged.bam" "$prefix.bam"
        echo "Step 2 完成"
    else
        echo "BAM 文件已存在,跳过"
    fi
    echo ""

    # ---------- Step 3: 转换为 pairs (pairtools parse) ----------
    echo "Step 3: 转换为 pairs 格式 (pairtools parse)..."
    if should_run "$prefix.pairs.gz" "$prefix.bam" "$SPCS_PATH" || [[ ! -s "$prefix.stats" ]] ||
        ! matches_pairs_columns "$prefix.pairs.gz" sam1 sam2 "${SELECT_COLUMNS[@]}"; then
        pairtools parse \
            -o "$staged.pairs.gz" \
            -c "${SPCS_PATH}" \
            --output-stats "$staged.stats" \
            --assembly "${ASSEMBLY}" \
            --flip \
            --add-columns "$ADD_COLUMNS" \
            --walks-policy mask \
            "$prefix.bam"
        gzip -t -- "$staged.pairs.gz"
        matches_pairs_columns "$staged.pairs.gz" sam1 sam2 "${SELECT_COLUMNS[@]}"
        mv -f -- "$staged.stats" "$prefix.stats"
        mv -f -- "$staged.pairs.gz" "$prefix.pairs.gz"
        echo "Step 3 完成"
    else
        echo "pairs 文件已存在,跳过"
    fi
    echo ""

    # ---------- Step 4: 排序 pairs (pairtools sort) ----------
    echo "Step 4: 排序 pairs 文件 (pairtools sort)..."
    if should_run "$prefix.sorted.pairs.gz" || [[ "$prefix.pairs.gz" -nt "$prefix.sorted.pairs.gz" ]] ||
        ! matches_pairs_columns "$prefix.sorted.pairs.gz" sam1 sam2 "${SELECT_COLUMNS[@]}"; then
        pairtools sort \
            --memory "${MEM_SORT}" \
            --nproc "${NPROC}" \
            -o "$staged.sorted.pairs.gz" \
            "$prefix.pairs.gz"
        gzip -t -- "$staged.sorted.pairs.gz"
        matches_pairs_columns "$staged.sorted.pairs.gz" sam1 sam2 "${SELECT_COLUMNS[@]}"
        mv -f -- "$staged.sorted.pairs.gz" "$prefix.sorted.pairs.gz"
        echo "Step 4 完成"
    else
        echo "排序文件已存在,跳过"
    fi
    echo ""

    # ---------- Step 5: 去重 (pairtools dedup) ----------
    echo "Step 5: 去重 (pairtools dedup)..."
    if should_run "$prefix.dedup.stats" || ! dedup_outputs_are_current "$prefix"; then
        dedup_and_split "$prefix" "$staged"
        echo "Step 5 完成"
    else
        echo "去重文件已存在,跳过"
    fi
    echo ""

    # ---------- Step 6: 选择高质量 pairs (pairtools select) ----------
    echo "Step 6: 选择高质量 pairs (pairtools select)..."
    if should_run "$prefix.nodups.UU.pairs.gz" ||
        [[ "$prefix.nodups.pairs.gz" -nt "$prefix.nodups.UU.pairs.gz" || "$prefix.nodups.UU.pairs.gz" -nt "$prefix.select.stats" || ! -s "$prefix.select.stats" ]] ||
        ! matches_pairs_columns "$prefix.nodups.UU.pairs.gz" "${SELECT_COLUMNS[@]}"; then
        pairtools select \
            "$SELECT_CONDITION" \
            "${SELECT_TYPES[@]}" \
            "$prefix.nodups.pairs.gz" \
            -o "$staged.nodups.UU.pairs.gz"
        gzip -t -- "$staged.nodups.UU.pairs.gz"

        pairtools stats \
            "$staged.nodups.UU.pairs.gz" \
            -o "$staged.select.stats"
        mv -f -- "$staged.select.stats" "$prefix.select.stats"
        mv -f -- "$staged.nodups.UU.pairs.gz" "$prefix.nodups.UU.pairs.gz"
        echo "Step 6 完成"
    else
        echo "高质量 pairs 文件已存在,跳过"
    fi
    echo ""

    echo "=========================================="
    echo "样本 $SAMPLE_ID 处理完成!"
    echo "最终 pairs 文件: ${OUTPUT_DIR}/pairtools/${SAMPLE_ID}.nodups.UU.pairs.gz"
    echo "=========================================="
    echo ""
)

# ==================== 并发控制 ====================
wait_for_slot() {
    local max_jobs="$1"
    while :; do
        local running
        running=$(jobs -r -p 2>/dev/null | wc -l)
        if (( running < max_jobs )); then
            break
        fi
        sleep 1
    done
}

# ==================== 主循环 ====================
SAMPLE_PIDS=()
FAILED=0
for SAMPLE_ID in "${SAMPLES[@]}"; do
    if (( MAX_PARALLEL > 1 )); then
        wait_for_slot "$MAX_PARALLEL"
        process_sample "$SAMPLE_ID" &
        SAMPLE_PIDS+=("$!")
    else
        process_sample "$SAMPLE_ID"
    fi
done

# 等所有并行任务结束，并报告失败。
for pid in "${SAMPLE_PIDS[@]}"; do
    if ! wait "$pid"; then
        FAILED=1
    fi
done
if (( FAILED )); then
    exit 1
fi

echo "所有样本处理完成!"
