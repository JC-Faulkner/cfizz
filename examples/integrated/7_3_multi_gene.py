#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
7_3 多基因多组学整合可视化

功能:
  - 19 gene 合并 GTF + ATAC/H3K27ac/CTCF/RNA × hiPSC_nor/hiPSC_var
  - 区域:chr17:75400000-76340000(7_× 统一范围)
  - 比较组:hiPSC_var--hiPSC_nor
  - 所有参数硬编码,直接 python 7_3_multi_gene.py 跑(不需要 CLI)
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from cfizz.api.integrated import quick_plot_integrated
from cfizz.api.integrated.heatmap_tracks import GenomeRange


# 关闭 USE_TRACK_YLIM 可让各轨道自动选择显示范围。
USE_TRACK_YLIM = True

if USE_TRACK_YLIM:
    TRACK_YLIM = {
        "max_value": [0.5, 0.5, 0.200, 0.200, 0.5, 0.5, 10, 10],
        "min_value": [0, 0, 0, 0, 0, 0, 0, 0],
    }
else:
    TRACK_YLIM = None

DEMO_DATA = Path(__file__).resolve().parent.parent.parent / "demo" / "data"

# 当某个基因缺少独立的 GTF 文件时，尝试从这个文件提取。
FULL_GTF_FILE = DEMO_DATA / "19_genes_subset.gtf"

HIC_FILES = {
    "hiPSC_nor": DEMO_DATA / "hiPSC_nor_chr17.mcool",
    "hiPSC_var": DEMO_DATA / "hiPSC_var_chr17.mcool",
}

GENE_GTF_DIR = DEMO_DATA

ENHANCER_BED_FILE = DEMO_DATA / "concordant_enhancer.chr17_75.4-76.34M.bed"

MERGED_BW_DIR = DEMO_DATA

RNA_BW_DIR = DEMO_DATA

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "demo" / "output" / "7_3_multi_gene"

# 区域扩展配置(bp)
SCALE_CONFIG = {
    "small": 100_000,
    "large": 1_000_000,
}

CHR_MAX_LENGTH = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559,
    "chr4": 190214555, "chr5": 181538259, "chr6": 170805979,
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717,
    "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189,
    "chr16": 90338345, "chr17": 83257441, "chr18": 80373285,
    "chr19": 58617616, "chr20": 64444167, "chr21": 46709983,
    "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
    "chrM": 16569,
}

DEFAULT_FLANK = 500_000

SAMPLE_COLORS = {
    "hiPSC_nor": "#666666",
    "hiPSC_var": "#C0392B",
}

# 顺序:hiPSC_nor 在前(对照组),hiPSC_var 在后(实验组)
COMPARISONS = {
    "hiPSC_var--hiPSC_nor": {
        "hic": ["hiPSC_nor", "hiPSC_var"],
        "atac": ["hiPSC_nor", "hiPSC_var"],
        "h3k27ac": ["hiPSC_nor", "hiPSC_var"],
        "ctcf": ["hiPSC_nor", "hiPSC_var"],
        "rna": ["hiPSC_nor", "hiPSC_var"],
    },
}


def require_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"缺少输入文件: {path}")
    return str(path)


def get_hic_path(sample: str) -> str:
    """获取 Hi-C mcool 路径"""
    return require_file(HIC_FILES[sample])


def get_bw_path(sample: str, assay_type: str, chrom: str) -> str:
    """获取 BigWig 文件路径"""
    if assay_type == "rna":
        return require_file(RNA_BW_DIR / f"{sample}_{chrom}_mean.bw")
    assay_name = {"atac": "ATAC-Seq", "h3k27ac": "CUTTag-H3K27ac", "ctcf": "CUTTag-CTCF"}[assay_type]
    return require_file(MERGED_BW_DIR / f"{sample}_{assay_name}_{chrom}_mean.bw")


def get_gene_gtf_path(gene_name: str) -> str:
    """获取基因 GTF 路径(已切好)"""
    gene_gtf = GENE_GTF_DIR / f"{gene_name}.gtf"
    if not gene_gtf.is_file():
        extract_gene_from_full_gtf(gene_name)
    return require_file(gene_gtf)


def get_enhancers_bed_path() -> str:
    """获取 Enhancers BED 文件路径"""
    return require_file(ENHANCER_BED_FILE)


def extract_gene_region(gene_name: str) -> dict:
    """从 GTF 提取基因坐标"""
    gtf_path = GENE_GTF_DIR / f"{gene_name}.gtf"
    if not gtf_path.exists():
        return {}
    with open(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 9:
                continue
            if parts[2] != "gene":
                continue
            attrs = {}
            for kv in parts[8].strip(";").split("; "):
                if " " in kv:
                    k, v = kv.split(" ", 1)
                    attrs[k.replace('"', "")] = v.replace('"', "")
            if attrs.get("gene_name") == gene_name:
                return {
                    "chrom": parts[0],
                    "start": int(parts[3]),
                    "end": int(parts[4]),
                    "strand": parts[6],
                    "gene_name": gene_name,
                }
    return {}


def parse_region(region_str: str) -> tuple:
    """解析 chr:start-end,限制在染色体边界"""
    parts = region_str.split(":")
    if len(parts) != 2:
        raise ValueError(f"区域格式错误: {region_str}")
    chrom, start_end = parts
    start, end = map(int, start_end.split("-"))

    chr_max = CHR_MAX_LENGTH.get(chrom, 83257441)
    start = max(1, start)
    end = min(chr_max, end)
    if start >= end:
        start = max(1, end - 100000)

    return chrom, start, end


def calculate_region(gene_info: dict, flank: int) -> str:
    """根据基因信息计算区域"""
    chrom = gene_info["chrom"]
    start = max(1, gene_info["start"] - flank)
    end = gene_info["end"] + flank
    return f"{chrom}:{start}-{end}"


def extract_gene_from_full_gtf(gene_name: str) -> str:
    """从全 GTF 提取指定 gene 并保存为 {gene_name}.gtf(缺失时自动补)
    移植自 l_2 L212-241。
    """
    gene_gtf_path = GENE_GTF_DIR / f"{gene_name}.gtf"
    if gene_gtf_path.exists():
        return str(gene_gtf_path)

    if not FULL_GTF_FILE.exists():
        print(f"  [警告] 全 GTF 文件不存在: {FULL_GTF_FILE}")
        return None

    GENE_GTF_DIR.mkdir(parents=True, exist_ok=True)
    gene_lines = []
    try:
        with open(FULL_GTF_FILE, "r") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 9:
                    continue
                attrs = {}
                for kv in parts[8].strip(";").split("; "):
                    if " " in kv:
                        k, v = kv.split(" ", 1)
                        attrs[k.replace('"', "")] = v.replace('"', "")
                if attrs.get("gene_name") == gene_name:
                    gene_lines.append(line.strip())
        if gene_lines:
            with open(gene_gtf_path, "w") as f:
                f.write("\n".join(gene_lines) + "\n")
            print(f"  [OK] 从全 GTF 提取: {gene_name} -> {gene_gtf_path}")
            return str(gene_gtf_path)
    except Exception as e:
        print(f"  [错误] 提取 gene '{gene_name}' 失败: {e}")
    return None


def merge_gtf_files(gene_names: list, output_path: str) -> None:
    """合并多个基因的 GTF 文件"""
    with open(output_path, "w", encoding="utf-8") as merged:
        for gene_name in gene_names:
            gtf_path = get_gene_gtf_path(gene_name)
            with open(gtf_path, encoding="utf-8") as gtf:
                contents = gtf.read().rstrip()
            if not contents:
                raise ValueError(f"GTF 文件为空: {gtf_path}")
            merged.write(contents + "\n")
            print(f"  [OK] 添加GTF: {gene_name}")
    print(f"  [合并] 已合并 {len(gene_names)} 个基因的GTF到: {output_path}")


def run_multi_gene_visualization(
    gene_names: list, comparison: str, region: str, **kwargs
):
    """多基因多组学可视化"""
    chrom, start, end = parse_region(region)
    genes_str = (
        "_".join(gene_names[:3])
        if len(gene_names) <= 3
        else f"{gene_names[0]}_etc{len(gene_names)}"
    )

    print(f"\n{'=' * 60}")
    print(f"多基因可视化: {', '.join(gene_names)} ({region})")
    print(f"比较组: {comparison}")
    print(f"{'=' * 60}")

    samples = COMPARISONS[comparison]

    hics = []
    for i, sample in enumerate(samples["hic"]):
        hic_path = get_hic_path(sample)
        hics.append({
            "file": hic_path,
            "triangle_ratio": 1,
            "cmap": "Reds",
            "color_scale": "linear",
            "balance": True,
            "name": sample,
            "flip_vertical": (i == 1),
        })
        print(f"  [OK] Hi-C {sample}")

    if not hics:
        raise ValueError(f"比较组没有配置 Hi-C 文件: {comparison}")

    tracks = [{
        "file": get_enhancers_bed_path(),
        "color": "purple",
        "name": "Enhancers",
        "height_cm": 0.8,
        "labels": False,
        "fontsize": 5,
        "line_width": 0.5,
    }]
    print("  [OK] Enhancers BED")

    bw_assay_order = ["atac", "h3k27ac", "ctcf", "rna"]

    bw_track_idx = 0
    for assay in bw_assay_order:
        for sample in samples[assay]:
            bw_path = get_bw_path(sample, assay, chrom)

            track_dict = {
                "file": bw_path,
                "color": SAMPLE_COLORS[sample],
                "name": f"{sample} {assay.upper()}",
                "height_cm": kwargs.get("track_height", 0.8),
                "min_value": 0,
            }

            injected = False
            if TRACK_YLIM:
                if "max_value" in TRACK_YLIM and bw_track_idx < len(TRACK_YLIM["max_value"]):
                    track_dict["max_value"] = TRACK_YLIM["max_value"][bw_track_idx]
                    injected = True
                if "min_value" in TRACK_YLIM and bw_track_idx < len(TRACK_YLIM["min_value"]):
                    track_dict["min_value"] = TRACK_YLIM["min_value"][bw_track_idx]
                    injected = True
                if injected:
                    print(f"  [T-7.6] 注入 BW track {bw_track_idx}: max={track_dict.get('max_value')}, min={track_dict.get('min_value')}")
                else:
                    print(f"  [T-7.6] BW track {bw_track_idx}: TRACK_YLIM 已设但无该 idx,保持默认 (min={track_dict.get('min_value')}, max=自动)")
            else:
                print(f"  [T-7.6] BW track {bw_track_idx}: TRACK_YLIM=None,保持默认 (min={track_dict.get('min_value')}, max=自动)")

            tracks.append(track_dict)
            bw_track_idx += 1
            print(f"  [OK] {assay.upper()} {sample}")

    if not gene_names:
        raise ValueError("没有配置基因 GTF")
    output_dir = Path(kwargs.get("output_dir", OUTPUT_DIR))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = f"MultiGene_{chrom}_{start}_{end}_{genes_str}_{comparison}"
    print(f"  输出: {output_dir / output_name}")

    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        if len(gene_names) == 1:
            gtf_path = get_gene_gtf_path(gene_names[0])
            print(f"  [OK] GTF: {gene_names[0]}")
        else:
            gtf_path = str(Path(staging) / "genes.gtf")
            merge_gtf_files(gene_names, gtf_path)

        # 第一条轨道紧邻 Hi-C 热图。
        tracks.insert(0, {
            "file": gtf_path,
            "color": "#666666",
            "name": None,
            "height_cm": kwargs.get("gtf_height", 0.5) * min(len(gene_names), 7),
            "gtf_style": "flybase",
            "labels": True,
            "fontsize": kwargs.get("fontsize", 5),
            "color_utr": "blue",
            "border_color": "black",
            "color_backbone": "black",
            "line_width": 1.0,
        })

        quick_plot_integrated(
            hics=hics,
            tracks=tracks,
            region=GenomeRange(chrom, start, end),
            output=str(Path(staging) / output_name),
            width_cm=kwargs.get("width", 6),
            gap_cm=kwargs.get("gap", 0.1),
            left_margin_cm=kwargs.get("left_margin", 1.0),
            right_margin_cm=kwargs.get("right_margin", 2.0),
            dpi=kwargs.get("dpi", 300),
        )
        plots = [Path(staging) / f"{output_name}.{ext}" for ext in ("png", "svg")]
        for plot in plots:
            if not plot.is_file() or plot.stat().st_size == 0:
                raise RuntimeError(f"缺少图像产物: {plot.name}")
        for plot in plots:
            plot.replace(output_dir / plot.name)

    print(f"  完成: {output_dir / output_name}.png")


def main():
    GENES = [
        "TMEM94", "CASKIN2", "TSEN54", "LLGL2", "RECQL5", "SAP30BP",
        "ITGB4", "GALK1", "UNK", "UNC13D", "WBP2", "TRIM65", "FBF1",
        "ACOX1", "SRP68", "GALR2", "FOXJ1", "RNF157", "UBALD2",
    ]
    REGION = "chr17:75400000-76340000"
    COMPARISON = "hiPSC_var--hiPSC_nor"

    output_dir = OUTPUT_DIR
    print("=" * 60)
    print("7_3: 多基因多组学整合可视化(基于 7_1 + l_2)")
    print("=" * 60)
    print(f"基因列表: {GENES}")
    print(f"绘图区域: {REGION}")
    print(f"比较组: {COMPARISON}")
    print(f"输出目录: {output_dir}")
    print("=" * 60)

    try:
        run_multi_gene_visualization(
            gene_names=GENES,
            comparison=COMPARISON,
            region=REGION,
            output_dir=str(output_dir),
            width=6,
            gap=0.1,
            track_height=0.8,
            gtf_height=0.5,
            fontsize=5,
            left_margin=1.0,
            right_margin=2.0,
            dpi=300,
        )
    except Exception as error:
        print(f"可视化失败: {error}", file=sys.stderr)
        return 1

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
