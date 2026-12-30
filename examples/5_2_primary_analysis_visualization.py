#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example 5_2: Primary Analysis Visualization

基于 5_1 的计算结果，可视化 4 个特征：
  1. Heatmap (generate_heatmap / generate_multi_heatmap)
  2. Compartment (plot_compartment / generate_multi_compartment)
  3. TAD (quick_plot_integrated)
  4. Loop (plot_heatmap_with_loops / plot_multi_heatmap_with_loops / quick_plot_integrated)

在 cfizz 根目录运行
  python examples/5_2_primary_analysis_visualization.py

可视化区域(chr17 demo mcool):
  - Heatmap/TAD/Loop: chr17:10_000_000 - 12_000_000 (2Mb @ 10kb)
  - Compartment: chr17 示例范围 (0-83M, 100kb)

复用 5_1 的结果，按需计算或读取 O/E 矩阵。
"""

import sys
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import hashlib
import json
import stat
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import BadZipFile

import matplotlib
matplotlib.use('Agg')
from cfizz.io.paths import (
    compartment as compartment_paths,
    cooler_basename,
    loop as loop_paths,
    tad as tad_paths,
)


DEMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo")
DATA_DIR = os.path.join(DEMO_DIR, "data")
OUTPUT_ROOT = os.path.join(DEMO_DIR, "output")
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "5_1_primary_analysis_template")

FASTA_PATH = os.environ.get("CFIZZ_FASTA", "/path/to/hg38.fa")

SAMPLES = {
    "hiPSC_var": os.path.join(DATA_DIR, "hiPSC_var_chr17.mcool"),
    "hiPSC_nor": os.path.join(DATA_DIR, "hiPSC_nor_chr17.mcool"),
}

COMP_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/compartment"
TAD_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/tad"
LOOP_COMPUTATION_DIR = f"{OUTPUT_DIR}/1_computation/loop"

VIZ_DIR = f"{OUTPUT_DIR}/2_visualization"
REGION_RESOLUTION = 10_000
COMPARTMENT_CHROM = "chr17"
COMPARTMENT_RESOLUTION = 100_000
CACHE_VERSION = 1


def nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def eigenvector_path(sample, comp_dir):
    return compartment_paths(
        sample, Path(comp_dir) / sample, COMPARTMENT_CHROM, COMPARTMENT_RESOLUTION
    )["eig_tsv"]


def insulation_table(sample, mcool, tad_dir):
    return tad_paths(sample, Path(tad_dir) / sample, REGION_RESOLUTION, (), mcool)["insulation_tsv"]


def loop_table(sample, mcool, loop_dir):
    return loop_paths(cooler_basename(mcool), Path(loop_dir) / sample, REGION_RESOLUTION)["loops_txt"]


def file_state(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"需要常规文件: {path}")
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino]


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_inputs(samples, tables, allow_empty_tables):
    inputs = []
    # Cooler files can be genome-wide; record file identity without reading their contents.
    for sample, uri in samples.items():
        filename, _, group = str(uri).partition("::")
        path = Path(filename).resolve()
        state = file_state(path)
        if state[0] == 0:
            raise ValueError(f"Cooler 文件为空: {path}")
        inputs.append([sample, str(path), group, state])
    for table in tables:
        path = Path(table).resolve()
        state = file_state(path)
        if not allow_empty_tables and state[0] == 0:
            raise ValueError(f"输入表为空: {path}")
        digest = file_digest(path)
        if file_state(path) != state:
            raise ValueError(f"读取时输入表发生变化: {path}")
        inputs.append([str(path), state, digest])
    return inputs


def plot_snapshot(block_dir, plot_dirs):
    states = {}
    for plot_dir in plot_dirs:
        folder = block_dir / plot_dir
        for suffix in ("*.png", "*.svg"):
            for path in folder.glob(suffix):
                if path.is_file():
                    states[path] = file_state(path)
    return states


def rendered_plot_stems(block_dir, plot_dirs, before):
    after = plot_snapshot(block_dir, plot_dirs)
    changed = {path for path, state in after.items() if state != before.get(path)}
    stems = {}
    for plot_dir in plot_dirs:
        pairs = [path.stem for path in changed if path.parent == block_dir / plot_dir
                 and path.suffix == ".png" and path.with_suffix(".svg") in changed]
        if len(pairs) != 1:
            raise ValueError(f"需要本次渲染输出的一组 PNG 和 SVG: {block_dir / plot_dir}")
        stems[plot_dir] = pairs[0]
    return stems


def valid_oe_array(path):
    import numpy as np

    try:
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(matrix, np.ndarray):
            matrix.close()
            return False
        return (matrix.dtype == np.float32 and matrix.ndim == 2
                and matrix.shape[0] > 0 and matrix.shape[0] == matrix.shape[1])
    except (OSError, ValueError, TypeError, EOFError, BadZipFile):
        return False


def output_digests(block_dir, plot_stems, oe_files, *, verify=False):
    paths = [block_dir / directory / f"{stem}{suffix}"
             for directory, stem in plot_stems.items() for suffix in (".png", ".svg")]
    paths.extend(oe_files)
    digests = {}
    for path in paths:
        state = file_state(path)
        if state[0] == 0:
            raise ValueError(f"产物为空: {path}")
        if verify:
            verify_output(path)
        digests[str(path.relative_to(block_dir))] = file_digest(path)
        if file_state(path) != state:
            raise ValueError(f"读取时产物发生变化: {path}")
    return digests


def verify_output(path):
    if path.suffix == ".png":
        from PIL import Image

        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError(f"无效的 PNG: {path}")
            image.verify()
    elif path.suffix == ".svg":
        if ElementTree.parse(path).getroot().tag != "{http://www.w3.org/2000/svg}svg":
            raise ValueError(f"无效的 SVG: {path}")
    elif path.suffix == ".npy" and not valid_oe_array(path):
        raise ValueError(f"无效的 O/E 矩阵: {path}")


def cache_matches(cache_path, inputs, plot_dirs, oe_files):
    try:
        record = json.loads(cache_path.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or record.get("version") != CACHE_VERSION
                or record.get("inputs") != inputs):
            return False
        stems = record.get("plots")
        if (not isinstance(stems, dict) or set(stems) != set(plot_dirs)
                or any(not isinstance(stem, str) or not stem or Path(stem).name != stem
                       for stem in stems.values())):
            return False
        return record.get("outputs") == output_digests(cache_path.parent, stems, oe_files)
    except (OSError, ValueError):
        return False


def write_cache(cache_path, inputs, stems, outputs):
    record = {"version": CACHE_VERSION, "inputs": inputs, "plots": stems, "outputs": outputs}
    with TemporaryDirectory(dir=cache_path.parent) as staging:
        pending = Path(staging) / cache_path.name
        pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        pending.replace(cache_path)


def visualize_heatmap(samples, viz_dir):
    """
    可视化基础热图(单 sample + 多 sample + quick_plot_integrated)
    范围:chr17:10–12 Mb, res=10kb
    """
    from cfizz.viz.heatmap import generate_heatmap, generate_multi_heatmap
    from cfizz.api.integrated.quick_plot import quick_plot_integrated
    from cfizz.api.integrated.heatmap_tracks import GenomeRange

    results = []
    chrom = "chr17"
    start_pos = 10_000_000
    end_pos = 12_000_000
    resolution = REGION_RESOLUTION

    for sample_name, mcool_path in samples.items():
        sample_viz_dir = f"{viz_dir}/heatmap/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)
        start = time.time()
        try:
            generate_heatmap(
                file_path=mcool_path,
                chrom=chrom,
                resolution=resolution,
                start_pos=start_pos,
                end_pos=end_pos,
                output_dir=sample_viz_dir,
                balance=False,
                cmap='Reds',
                formats=('png', 'svg'),
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_viz_dir = f"{viz_dir}/heatmap/multi"
    os.makedirs(multi_viz_dir, exist_ok=True)
    start = time.time()
    try:
        generate_multi_heatmap(
            file_paths=list(samples.values()),
            sample_names=list(samples.keys()),
            chrom=chrom,
            resolution=resolution,
            start_pos=start_pos,
            end_pos=end_pos,
            output_dir=multi_viz_dir,
            balance=False,
            cmap='Reds',
            plot_size=4, 
            formats=('png', 'svg'),
        )
        elapsed = time.time() - start
        results.append(("multi", 'success', elapsed))
        print(f"  ✅ multi: {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start
        results.append(("multi", 'error', elapsed))
        print(f"  ❌ multi: {e}")

    qp_viz_dir = f"{viz_dir}/heatmap/quick_plot_integrated"
    os.makedirs(qp_viz_dir, exist_ok=True)
    start = time.time()
    try:
        hics = []
        for i, (sample_name, mcool_path) in enumerate(samples.items()):
            flip = (i == 1)  # 第二个 sample 翻转对齐
            hics.append({
                'file': mcool_path,
                'name': sample_name,
                'cmap': 'Reds',
                'color_scale': 'linear',
                'balance': False,
                'resolution': resolution,
                'flip_vertical': flip,
                'triangle_ratio': 1,
            })
        output = f"{qp_viz_dir}/heatmap_quick_plot"
        quick_plot_integrated(
            hics=hics,
            region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
            output=output,
            n_tracks=0,
            dpi=300,
            width_cm=6.0,
        )
        elapsed = time.time() - start
        results.append(("quick_plot_integrated", 'success', elapsed))
        print(f"  ✅ quick_plot_integrated: {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start
        results.append(("quick_plot_integrated", 'error', elapsed))
        print(f"  ❌ quick_plot_integrated: {e}")

    return results


def visualize_compartment(samples, viz_dir, comp_dir):

    """
    可视化 Compartment(单 sample + 多 sample)
    范围:chr17 示例范围(0 - 83M), res=100kb
    流程:
      1. load_or_compute_oe_matrix() 算 O/E 矩阵(缓存 npy)
      2. plot_compartment 单 sample 画图(读路径)
      3. generate_multi_compartment 多 sample 画图(读路径列表)
    """
    from cfizz.viz.compartment import (
        plot_compartment,
        generate_multi_compartment,
    )
    from cfizz.analyze.oe import load_or_compute_oe_matrix

    results = []
    chrom = COMPARTMENT_CHROM
    start_pos = 0
    end_pos = 83_000_000  # 固定展示 0–83 Mb，设为 None 可覆盖末尾不足一个 bin 的区段
    resolution = COMPARTMENT_RESOLUTION

    multi_eig_paths = []
    multi_oe_paths = []
    multi_sample_names = []

    for sample_name, mcool_path in samples.items():
        sample_viz_dir = f"{viz_dir}/compartment/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)

        eig_path = eigenvector_path(sample_name, comp_dir)
        if not nonempty_file(Path(eig_path)):
            print(f"  ❌ {sample_name}: 5_1 eigenvector 缺失或为空: {eig_path}")
            results.append((sample_name, 'error', 0))
            continue

        # 缓存到 sample_viz_dir(避免污染 5_1 的 1_computation 目录)
        start = time.time()
        try:
            oe_npy_path = compartment_paths(
                sample_name, sample_viz_dir, chrom, resolution
            )["oe_npy"]
            oe_matrix, _ = load_or_compute_oe_matrix(
                mcool_path=mcool_path,
                chrom=chrom,
                resolution=resolution,
                output_dir=sample_viz_dir,
                sample_name=sample_name,
                balance=False,
                force_recompute=not valid_oe_array(Path(oe_npy_path)),
            )
            print(f"  [{sample_name}] O/E 矩阵 shape: {oe_matrix.shape}, "
                  f"elapsed: {time.time()-start:.1f}s")

            plot_result = plot_compartment(
                eig_tsv_path=eig_path,
                oe_npy_path=oe_npy_path,
                output_dir=sample_viz_dir,
                chrom=chrom,
                resolution=resolution,
                start_pos=start_pos,
                end_pos=end_pos,
                sample_name=sample_name,
            )
            if plot_result["status"] != "success":
                raise ValueError(plot_result["error"])
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")

            multi_eig_paths.append(eig_path)
            multi_oe_paths.append(oe_npy_path)
            multi_sample_names.append(sample_name)
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    if len(multi_eig_paths) >= 2:
        multi_viz_dir = f"{viz_dir}/compartment/multi"
        os.makedirs(multi_viz_dir, exist_ok=True)
        start = time.time()
        try:
            multi_result = generate_multi_compartment(
                eig_tsv_paths=multi_eig_paths,
                oe_npy_paths=multi_oe_paths,
                output_dir=multi_viz_dir,
                sample_names=multi_sample_names,
                chrom=chrom,
                resolution=resolution,
                start_pos=start_pos,
                end_pos=end_pos,
                plot_size=4
            )
            if multi_result["status"] != "success":
                raise ValueError([r.get("error") for r in multi_result["results"] if "error" in r])
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("multi", 'error', elapsed))
            print(f"  ❌ multi: {e}")

    return results


def visualize_tad(samples, viz_dir, tad_dir):
    """
    可视化 TAD(单 sample + 多 sample)
    范围:chr17:10–12 Mb, res=10kb, window=100kb

    使用 quick_plot_integrated + insulation_path (参考 3_2_tad_visualization.py)
    """
    from cfizz.api.integrated.quick_plot import quick_plot_integrated
    from cfizz.api.integrated.heatmap_tracks import GenomeRange

    results = []
    chrom = "chr17"
    start_pos = 10_000_000
    end_pos = 12_000_000
    resolution = REGION_RESOLUTION
    window_size = 100_000

    valid_pairs = []
    for sample_name, mcool_path in samples.items():
        insulation_path = insulation_table(sample_name, mcool_path, tad_dir)
        if nonempty_file(Path(insulation_path)):
            valid_pairs.append((sample_name, mcool_path, insulation_path))
        else:
            print(f"  ❌ {sample_name}: insulation TSV 缺失或为空: {insulation_path}")
            results.append((sample_name, 'error', 0))

    for sample_name, mcool_path, insulation_path in valid_pairs:
        sample_viz_dir = f"{viz_dir}/tad/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)

        start = time.time()
        try:
            output = f"{sample_viz_dir}/{sample_name}_tad"
            quick_plot_integrated(
                hics=[{
                    'file': mcool_path,
                    'triangle_ratio': 1,
                    'cmap': 'Reds',
                    'balance': False,
                    'name': sample_name,
                    'insulation_path': insulation_path,
                    'window_size': window_size,
                    'boundary_cmap': 'Blues',
                    'boundary_alpha': 0.9
                }],
                tracks=[],
                region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
                output=output,
                width_cm=6,
                gap_cm=0.2,
                left_margin_cm=1.0,
                right_margin_cm=2.0,
                dpi=300
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_viz_dir = f"{viz_dir}/tad/multi"
    os.makedirs(multi_viz_dir, exist_ok=True)
    
    if len(valid_pairs) >= 2:
        start = time.time()
        try:
            # hiPSC_var 不翻转, hiPSC_nor 翻转用于对齐比较, 配色统一用 Reds
            hics = []
            for i, (sample_name, mcool_path, insulation_path) in enumerate(valid_pairs):
                flip = (i == 1)
                hics.append({
                    'file': mcool_path,
                    'triangle_ratio': 0.5,
                    'cmap': 'Reds',
                    'balance': False,
                    'name': sample_name,
                    'flip_vertical': flip,
                    'insulation_path': insulation_path,  # 各自用自己的 boundary
                    'window_size': window_size,
                    'boundary_cmap': 'Blues',
                    'boundary_alpha': 0.9
                })
            
            output = f"{multi_viz_dir}/tad_multi"
            quick_plot_integrated(
                hics=hics,
                tracks=[],
                region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
                output=output,
                width_cm=6,
                gap_cm=0.2,
                left_margin_cm=1.0,
                right_margin_cm=2.0,
                dpi=300
            )
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("multi", 'error', elapsed))
            print(f"  ❌ multi: {e}")

    return results


def visualize_loop(samples, viz_dir, loop_dir):
    """
    可视化 Loop(单 sample + 多 sample + quick_plot_integrated)
    范围:chr17:10–12 Mb, res=10kb
    """
    from cfizz.viz.loop import (
        plot_heatmap_with_loops,
        plot_multi_heatmap_with_loops,
    )
    from cfizz.api.integrated.quick_plot import quick_plot_integrated
    from cfizz.api.integrated.heatmap_tracks import GenomeRange

    results = []
    chrom = "chr17"
    start_pos = 10_000_000
    end_pos = 12_000_000
    resolution = REGION_RESOLUTION

    valid_pairs = []
    for sample_name, mcool_path in samples.items():
        sample_viz_dir = f"{viz_dir}/loop/{sample_name}"
        os.makedirs(sample_viz_dir, exist_ok=True)

        loops_path = loop_table(sample_name, mcool_path, loop_dir)

        if not os.path.isfile(loops_path):
            print(f"  ❌ {sample_name}: loops.txt 缺失: {loops_path}")
            results.append((sample_name, 'error', 0))
            continue

        start = time.time()
        try:
            # 空的 loops.txt 代表没有检测到 loop，此时只绘制热图。
            loops_path = loops_path if os.path.getsize(loops_path) else None
            valid_pairs.append((sample_name, mcool_path, loops_path))
            output_path = f"{sample_viz_dir}/{sample_name}_loops"
            plot_heatmap_with_loops(
                mcool_path=mcool_path,
                loops_path=loops_path,
                output_path=output_path,
                chrom=chrom,
                start=start_pos,
                end=end_pos,
                resolution=resolution,
                loop_color='blue',
                loop_alpha=0.6,
                loop_size=8,
                balance=False,
            )
            elapsed = time.time() - start
            results.append((sample_name, 'success', elapsed))
            print(f"  ✅ {sample_name}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append((sample_name, 'error', elapsed))
            print(f"  ❌ {sample_name}: {e}")

    multi_viz_dir = f"{viz_dir}/loop/multi"
    os.makedirs(multi_viz_dir, exist_ok=True)
    if len(valid_pairs) >= 2:
        start = time.time()
        try:
            output_path = f"{multi_viz_dir}/loops_multi"
            plot_multi_heatmap_with_loops(
                mcool_paths=[p[1] for p in valid_pairs],
                loops_paths=[p[2] for p in valid_pairs],
                output_path=output_path,
                sample_names=[p[0] for p in valid_pairs],
                chrom=chrom,
                start=start_pos,
                end=end_pos,
                resolution=resolution,
                loop_color='blue',
                loop_alpha=0.6,
                loop_size=8,
                balance=False,
                plot_size=4,
            )
            elapsed = time.time() - start
            results.append(("multi", 'success', elapsed))
            print(f"  ✅ multi: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("multi", 'error', elapsed))
            print(f"  ❌ multi: {e}")

    # hiPSC_var 不翻转, hiPSC_nor 翻转用于对齐比较
    qp_viz_dir = f"{viz_dir}/loop/quick_plot_integrated"
    os.makedirs(qp_viz_dir, exist_ok=True)
    if len(valid_pairs) >= 2:
        start = time.time()
        try:
            hics = []
            for i, (sample_name, mcool_path, loops_path) in enumerate(valid_pairs):
                flip = (i == 1)
                hics.append({
                    'file': mcool_path,
                    'name': sample_name,
                    'cmap': 'Reds',
                    'color_scale': 'linear',
                    'balance': False,
                    'resolution': resolution,
                    'flip_vertical': flip,
                    'loops_path': loops_path,
                    'loop_color': 'blue',
                    'loop_alpha': 0.8,
                    'loop_size': 8,
                })
            output = f"{qp_viz_dir}/quick_plot_integrated"
            quick_plot_integrated(
                hics=hics,
                region=GenomeRange(chrom=chrom, start=start_pos, end=end_pos),
                output=output,
                n_tracks=0,
                dpi=3000,
                width_cm=6.0,
            )
            elapsed = time.time() - start
            results.append(("quick_plot_integrated", 'success', elapsed))
            print(f"  ✅ quick_plot_integrated: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            results.append(("quick_plot_integrated", 'error', elapsed))
            print(f"  ❌ quick_plot_integrated: {e}")

    return results


def main():
    print("=" * 70)
    print("Example 5_2: Primary Analysis Visualization")
    print("=" * 70)
    print(f"  样本: {list(SAMPLES.keys())}")
    print(f"  输入: {OUTPUT_DIR}/1_computation/  (5_1 产物)")
    print(f"  输出: {VIZ_DIR}/")
    print()
    print("4 个块，14 张图。产物齐全的块会跳过。")
    print("  1. Heatmap         (chr17:10-12M, 10kb)  4 个: hiPSC_var, hiPSC_nor, multi, quick_plot_integrated")
    print("  2. Compartment     (chr17 示例范围, 100kb)     3 个: hiPSC_var, hiPSC_nor, multi")
    print("  3. TAD             (chr17:10-12M, 10kb)  3 个: hiPSC_var, hiPSC_nor, multi")
    print("  4. Loop            (chr17:10-12M, 10kb)  4 个: hiPSC_var, hiPSC_nor, multi, quick_plot_integrated")
    print()

    os.makedirs(VIZ_DIR, exist_ok=True)
    overall_start = time.time()

    summaries = {}

    def run_block(step, label, plot_dirs, visualize, *args, tables=(),
                  allow_empty_tables=False, oe_files=()):
        print("\n" + "=" * 70)
        print(f"Step {step}: {label} 可视化")
        print("=" * 70)
        block_dir = Path(VIZ_DIR) / label.lower()
        cache_path = block_dir / ".visualization-cache.json"
        try:
            try:
                inputs = block_inputs(SAMPLES, tables, allow_empty_tables)
            except (OSError, ValueError):
                cache_path.unlink(missing_ok=True)
                raise

            if cache_matches(cache_path, inputs, plot_dirs, oe_files):
                print("  ⏭️  产物齐全，跳过整块")
                summaries[label] = "skipped"
                return True

            cache_path.unlink(missing_ok=True)
            before = plot_snapshot(block_dir, plot_dirs)
            results = visualize(SAMPLES, VIZ_DIR, *args)
            successful_plots = [name for name, status, _ in results if status == "success"]
            summaries[label] = f"{len(successful_plots)}/{len(plot_dirs)}"
            if len(results) != len(plot_dirs) or set(successful_plots) != set(plot_dirs):
                return False

            stems = rendered_plot_stems(block_dir, plot_dirs, before)
            outputs = output_digests(block_dir, stems, oe_files, verify=True)
            if block_inputs(SAMPLES, tables, allow_empty_tables) != inputs:
                raise ValueError("渲染时输入发生变化")
            write_cache(cache_path, inputs, stems, outputs)
            return True
        except Exception as error:
            summaries[label] = "error"
            print(f"  ❌ {label}: {error}")
            return False

    plot_dirs = (*SAMPLES, "multi")
    quick_plot_dirs = (*plot_dirs, "quick_plot_integrated")
    oe_files = []
    for sample in SAMPLES:
        paths = compartment_paths(
            sample, Path(VIZ_DIR) / "compartment" / sample,
            COMPARTMENT_CHROM, COMPARTMENT_RESOLUTION,
        )
        oe_files.extend(Path(paths[key]) for key in ("oe_npy", "oe_meta_json"))
    heatmap_ok = run_block(1, "Heatmap", quick_plot_dirs, visualize_heatmap)
    compartment_ok = run_block(
        2, "Compartment", plot_dirs, visualize_compartment, COMP_COMPUTATION_DIR,
        tables=[eigenvector_path(sample, COMP_COMPUTATION_DIR) for sample in SAMPLES],
        oe_files=oe_files,
    )
    tad_ok = run_block(
        3, "TAD", plot_dirs, visualize_tad, TAD_COMPUTATION_DIR,
        tables=[insulation_table(sample, mcool, TAD_COMPUTATION_DIR)
                for sample, mcool in SAMPLES.items()],
    )
    loop_ok = run_block(
        4, "Loop", quick_plot_dirs, visualize_loop, LOOP_COMPUTATION_DIR,
        tables=[loop_table(sample, mcool, LOOP_COMPUTATION_DIR)
                for sample, mcool in SAMPLES.items()],
        allow_empty_tables=True,
    )
    succeeded = heatmap_ok and compartment_ok and tad_ok and loop_ok

    total_elapsed = time.time() - overall_start
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    for label, status in summaries.items():
        print(f"  {label + ':':12} {status}")
    print(f"\n  总耗时: {total_elapsed:.1f}s")
    print("\n  产物结构:")
    print(f"    {VIZ_DIR}/")
    print("      heatmap/{hiPSC_var, hiPSC_nor, multi, quick_plot_integrated}/")
    print("      compartment/{hiPSC_var, hiPSC_nor, multi}/")
    print("      tad/{hiPSC_var, hiPSC_nor, multi}/")
    print("      loop/{hiPSC_var, hiPSC_nor, multi, quick_plot_integrated}/")

    print("\n" + "=" * 70)
    print("✅ Done!" if succeeded else "❌ 可视化未完成，请检查以上错误。")
    print("=" * 70)
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
