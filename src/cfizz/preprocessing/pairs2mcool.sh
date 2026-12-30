#!/bin/bash
# 将筛选后的 pairs 转换为逐层平衡的多分辨率 mcool。

set -euo pipefail

# ==================== 默认值 ====================
BASE_RESOLUTION="1000"
RESOLUTIONS="5000,10000,25000,50000,100000,250000,500000,1000000"
NPROC=8
MAX_PARALLEL=1
OVERWRITE=0

SAMPLES=()
OUTPUT_ROOT=""
CHROM_SIZES=""

# ==================== usage ====================
usage() {
    cat <<'EOF'
pairs2mcool.sh — pairs.gz -> 多分辨率 mcool + balance

用法:
    bash cfizz/preprocessing/pairs2mcool.sh --samples <S1> [S2 ...] \
        --output-root <DIR> --chrom-sizes <FILE> \
        [--base-resolution 1000] [--resolutions 5000,...,1000000] \
        [--nproc N] [--max-parallel N] [--overwrite] [--no-skip]

必填参数:
    --samples         空格分隔的样本 ID 列表
    --output-root     输出根目录(应与 fastq2pairs.sh 共享同一个)
    --chrom-sizes     染色体大小文件

可选参数:
    --base-resolution 基础分辨率(默认 1000)
    --resolutions     多分辨率层级,逗号分隔(默认 5000,10000,25000,50000,100000,250000,500000,1000000)
    --nproc           balance 线程(默认 8)
    --max-parallel    同时处理的样本数(默认 1;cooler cload 也吃内存)
    --overwrite       已存在产物也覆盖
    --no-skip         同 --overwrite
    -h, --help        显示此帮助

行为说明:
    1. 3 步流水线:cooler cload pairs -> cooler zoomify -> cooler balance
    2. 默认复用比输入更新的产物，且 mcool 的已平衡层级须与指定的数值分辨率及基础分辨率一致
    3. 输入文件:<output-root>/<sample_id>/pairtools/<sample_id>.nodups.UU.pairs.gz
       该文件应由 fastq2pairs.sh 跑出来
    4. 输出文件:<output-root>/<sample_id>/<sample_id>_<base-res>.cool
               <output-root>/<sample_id>/<sample_id>_<base-res>.mcool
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
            --output-root)
                OUTPUT_ROOT="$2"; shift 2 ;;
            --output-root=*)
                OUTPUT_ROOT="${1#*=}"; shift ;;
            --chrom-sizes)
                CHROM_SIZES="$2"; shift 2 ;;
            --chrom-sizes=*)
                CHROM_SIZES="${1#*=}"; shift ;;
            --base-resolution)
                BASE_RESOLUTION="$2"; shift 2 ;;
            --base-resolution=*)
                BASE_RESOLUTION="${1#*=}"; shift ;;
            --resolutions)
                RESOLUTIONS="$2"; shift 2 ;;
            --resolutions=*)
                RESOLUTIONS="${1#*=}"; shift ;;
            --nproc)
                NPROC="$2"; shift 2 ;;
            --nproc=*)
                NPROC="${1#*=}"; shift ;;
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
if [[ -z "$OUTPUT_ROOT" ]]; then
    echo "错误: 必须通过 --output-root 指定输出根目录" >&2
    exit 1
fi
if [[ -z "$CHROM_SIZES" ]]; then
    echo "错误: 必须通过 --chrom-sizes 指定染色体大小文件" >&2
    exit 1
fi

# ==================== 静态检查 ====================
if [[ ! -f "$CHROM_SIZES" ]]; then
    echo "错误: 找不到染色体大小文件 $CHROM_SIZES" >&2
    exit 1
fi
need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "错误: 未找到依赖命令: $1" >&2; exit 1; }; }
need_cmd cooler
need_cmd python

# cooler balance --check 只验证列名。一次打开文件，核对各层实际收敛状态。
check_weights() {
    python - "$1" <<'PY'
import sys
import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as matrix:
    for layer in matrix["resolutions"].values():
        weights = layer.get("bins/weight")
        if weights is None or not np.all(weights.attrs.get("converged", False)):
            sys.exit(f"{layer.name} 缺少已收敛的权重")
        values = weights[:]
        if not np.any(np.isfinite(values) & (values > 0)):
            sys.exit(f"{layer.name} 没有可用的平衡权重")
PY
}

# ==================== 横幅 ====================
echo "=== Hi-C 数据处理:pairs.gz -> mcool (balance) ==="
echo "输出根目录:    $OUTPUT_ROOT"
echo "染色体大小:    $CHROM_SIZES"
echo "基础分辨率:    ${BASE_RESOLUTION}bp"
echo "多分辨率:      $RESOLUTIONS"
echo "平衡线程数:    $NPROC"
echo "并发样本数:    $MAX_PARALLEL"
echo "样本列表:      ${SAMPLES[*]}"
echo ""

# 复用时，mcool 层级须与指定分辨率和 zoomify 保留的基础分辨率一致。
mcool_matches_request() {
    local mcool="$1" paths resolution expected actual
    local positive_bp='[[:space:]]*\+?0*([1-9][0-9]*)[[:space:]]*'
    local -a requested layers

    # 级数语法交给 zoomify 解析。read 会忽略末尾的逗号，因此先检查。
    [[ -n "$RESOLUTIONS" && "$RESOLUTIONS" != *, ]] || return 1
    IFS=, read -r -a requested <<< "${RESOLUTIONS//$'\n'/ }"
    for resolution in "$BASE_RESOLUTION" "${requested[@]}"; do
        [[ "$resolution" =~ ^$positive_bp$ ]] || return 1
        layers+=("${mcool}::/resolutions/${BASH_REMATCH[1]}")
    done

    paths=$(cooler ls "$mcool") || return 1
    expected=$(printf '%s\n' "${layers[@]}" | LC_ALL=C sort -u) || return 1
    actual=$(LC_ALL=C sort <<< "$paths") || return 1
    [[ "$actual" == "$expected" ]] || return 1

    check_weights "$mcool"
}

# ==================== 单样本处理函数 ====================
# 路径派生约定:pairtools 文件在 <output-root>/<sample_id>/pairtools/
#              cool / mcool 输出到 <output-root>/<sample_id>/(即同根的 sample 子目录)
process_sample() (
    local sample_id="$1"
    local input_dir="${OUTPUT_ROOT}/${sample_id}/pairtools"
    local output_dir="${OUTPUT_ROOT}/${sample_id}"
    local input_pairs="${input_dir}/${sample_id}.nodups.UU.pairs.gz"

    echo "=== 开始处理样本: $sample_id ==="

    # 检查输入文件
    if [[ ! -f "$input_pairs" ]]; then
        echo "错误: 找不到输入文件 $input_pairs" >&2
        return 1
    fi

    echo "[$sample_id] 输入文件: $input_pairs"

    # 确保 cool / mcool 输出目录存在
    mkdir -p "$output_dir"

    local bins_spec="${CHROM_SIZES}:${BASE_RESOLUTION}"
    local filename="${sample_id}_${BASE_RESOLUTION}"
    local out_cool="$output_dir/$filename.cool"
    local out_mcool="$output_dir/$filename.mcool"
    local rebuild_cool=0

    if [[ "$OVERWRITE" -eq 1 || ! -s "$out_cool" || "$input_pairs" -nt "$out_cool" || "$CHROM_SIZES" -nt "$out_cool" ]]; then
        rebuild_cool=1
    fi
    if [[ "$rebuild_cool" -eq 0 && -s "$out_mcool" && ! "$out_cool" -nt "$out_mcool" && ! "$input_pairs" -nt "$out_mcool" ]] &&
        mcool_matches_request "$out_mcool"; then
        echo "[$sample_id] cool 和 mcool 文件已存在,跳过"
    else
        local workdir cool_input="$out_cool" staged_mcool paths path
        workdir=$(mktemp -d "$output_dir/.pairs2mcool.XXXXXXXX")
        trap 'rm -rf -- "$workdir"' EXIT
        staged_mcool="$workdir/$filename.mcool"

        # ---------- 步骤 1: 生成基础分辨率 cool 文件 ----------
        if (( rebuild_cool )); then
            cool_input="$workdir/$filename.cool"
            echo "[$sample_id] 执行 cooler cload pairs"
            cooler cload pairs -c1 2 -p1 3 -c2 4 -p2 5 "$bins_spec" "$input_pairs" "$cool_input"
        else
            echo "[$sample_id] cool 文件已存在,跳过 cload"
        fi

        # ---------- 步骤 2: 生成 mcool(多分辨率) ----------
        echo "[$sample_id] 执行 cooler zoomify --resolutions $RESOLUTIONS"
        cooler zoomify --resolutions "$RESOLUTIONS" -o "$staged_mcool" "$cool_input"

        # ---------- 步骤 3: balance(逐分辨率) ----------
        paths=$(cooler ls "$staged_mcool")
        if [[ -z "$paths" ]]; then
            echo "错误: cooler zoomify 未生成任何矩阵: $sample_id" >&2
            return 1
        fi
        while IFS= read -r path; do
            cooler balance --force --convergence-policy error --nproc "$NPROC" "$path"
        done <<< "$paths"
        check_weights "$staged_mcool"

        if (( rebuild_cool )); then
            mv -f -- "$cool_input" "$out_cool"
        fi
        mv -f -- "$staged_mcool" "$out_mcool"
    fi

    echo "[$sample_id] 完成!"
    echo "[$sample_id] 输出: $out_mcool"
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
echo "=== 阶段 1:生成 cool 和 mcool ==="
SAMPLE_PIDS=()
FAILED=0
for sample_id in "${SAMPLES[@]}"; do
    if (( MAX_PARALLEL > 1 )); then
        wait_for_slot "$MAX_PARALLEL"
        process_sample "$sample_id" &
        SAMPLE_PIDS+=("$!")
    else
        process_sample "$sample_id"
    fi
done

for pid in "${SAMPLE_PIDS[@]}"; do
    if ! wait "$pid"; then
        FAILED=1
    fi
done
if (( FAILED )); then
    exit 1
fi

echo "=== 全部完成 ==="
echo "输出文件:"
for sample_id in "${SAMPLES[@]}"; do
    echo "  ${sample_id}: ${OUTPUT_ROOT}/${sample_id}/*.mcool"
done
