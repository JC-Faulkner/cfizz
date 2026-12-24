"""

借鉴NeoLoopFinder的简洁设计 + pyGenomeTracks的配置系统

快速、简单、高效的基因组轨道可视化
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Union
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import matplotlib
matplotlib.use('Agg')


@dataclass
class GenomeRange:
    """
    基因组区域 - 轻量级数据结构
    """
    chrom: str
    start: int
    end: int

    @property
    def size(self) -> int:
        """区域大小"""
        return self.end - self.start

    def __str__(self) -> str:
        """字符串表示"""
        return f"{self.chrom}:{self.start:,}-{self.end:,}"

    def overlaps(self, other: 'GenomeRange') -> bool:
        """检查是否与其他区域重叠"""
        return (self.chrom == other.chrom and
                self.start < other.end and
                self.end > other.start)


@dataclass
class TrackConfig:
    """简化的Track配置"""
    file: str
    type: str  # 'bigwig' | 'gtf' | 'bed'
    color: str = 'blue'
    alpha: float = 0.8
    number_of_bins: int = 700
    summary_method: str = 'mean'
    plot_type: str = 'fill'  # 'fill' | 'line' | 'points'
    line_width: float = 0  # Line width for 'line' plot type
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    labels: bool = True
    fontsize: int = 5
    name: Optional[str] = None

    # GTF-specific parameters (following pyGenomeTracks design)
    gtf_style: str = 'flybase'  # 'flybase' | 'UCSC' | 'tssarrow' | 'exonarrows'
    border_color: str = 'black'
    color_utr: str = '#666666'  # UTR color (default blue, same as exon)
    color_backbone: str = 'black'  # Backbone color
    color_arrow: str = 'black'  # Arrow color
    line_width: float = 0.5
    height_utr: float = 1.0  # UTR height relative to coding region
    height_intron: float = 0.5  # Intron height relative to exon
    arrowhead_fraction: float = 0.004  # Fraction of region width for arrowhead
    arrowhead_included: bool = False  # Whether arrowhead is included in interval
    arrow_interval: int = 2  # Distance between arrows
    prefered_name: str = 'transcript_name'  # Use transcript_name or gene_name


class SimpleTrack:
    """简化的Track - 借鉴NeoLoopFinder的设计"""

    def __init__(self, file_path: str, track_type: str, **kwargs):
        """
        初始化Track

        Args:
            file_path: 数据文件路径
            track_type: track类型 ('bigwig', 'gtf', 'bed')
            **kwargs: 配置参数
        """
        self.file_path = str(file_path)
        self.track_type = track_type
        self.config = TrackConfig(
            file=self.file_path,
            type=track_type,
            **kwargs
        )

        self.log = logging.getLogger(__name__)

        if track_type == 'bigwig':
            self._open_bigwig()
            # 处理plot_type参数，支持 'line:0.5' 格式
            self._process_plot_type()
        elif track_type in ['gtf', 'bed']:
            self._read_intervals()

    def _open_bigwig(self):
        """打开BigWig文件"""
        try:
            import pyBigWig
            self.bw = pyBigWig.open(self.file_path)
        except Exception as e:
            self.log.error(f"Failed to open BigWig file: {e}")
            raise

    def _process_plot_type(self):
        """
        处理plot_type参数，支持 'line:0.5' 格式
        参考pyGenomeTracks的设计
        """
        if hasattr(self.config, 'plot_type') and isinstance(self.config.plot_type, str):
            if self.config.plot_type.find(":") > 0:
                try:
                    plot_type, size_str = self.config.plot_type.split(":")
                    self.config.plot_type = plot_type
                    size = float(size_str)
                    if plot_type == 'line':
                        self.config.line_width = size
                    elif plot_type == 'points':
                        pass
                except (ValueError, AttributeError) as e:
                    self.log.warning(f"Invalid plot_type format: {self.config.plot_type}. "
                                   f"Using default. Error: {e}")

    def _read_intervals(self):
        """读取区间数据 (GTF/BED)"""
        try:
            if self.track_type == 'gtf':
                self.interval_data = self._read_gtf()
            elif self.track_type == 'bed':
                self.interval_data = self._read_bed()
        except Exception as e:
            self.log.error(f"Failed to read {self.track_type} file: {e}")
            raise

    def _read_gtf(self) -> List[Dict[str, Any]]:
        """
        读取GTF文件
        参考 pyGenomeTracks 的实现，默认合并转录本和合并重叠外显子
        """
        import gzip

        raw_data = []
        open_func = gzip.open if self.file_path.endswith('.gz') else open
        mode = 'rt'

        with open_func(self.file_path, mode) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split('\t')
                if len(parts) < 8:
                    continue

                chrom = parts[0]
                feature = parts[2]
                start = int(parts[3])
                end = int(parts[4])
                strand = parts[6]

                attrs = {}
                if len(parts) > 8:
                    attr_str = parts[8]
                    pairs = attr_str.split(';')
                    for pair in pairs:
                        pair = pair.strip()
                        if not pair:
                            continue
                        if ' ' in pair:
                            key, value = pair.split(' ', 1)
                            value = value.strip('"')
                            attrs[key] = value

                raw_data.append({
                    'chrom': chrom,
                    'start': start,
                    'end': end,
                    'strand': strand,
                    'feature': feature,
                    'attrs': attrs
                })

        genes = self._merge_transcripts(raw_data)

        for gene in genes:
            if 'exons' in gene:
                gene['exons'] = self._merge_overlapping_exons(gene['exons'])

        return genes

    def _merge_transcripts(self, data: List[Dict]) -> List[Dict[str, Any]]:
        """
        合并同一基因的所有转录本为一个基因
        参考 pyGenomeTracks readGtf.py 的实现
        """
        genes = {}
        for feature in data:
            gene_id = feature['attrs'].get('gene_id', '')
            if not gene_id:
                continue

            if gene_id not in genes:
                genes[gene_id] = {
                    'gene_id': gene_id,
                    'chrom': feature['chrom'],
                    'strand': feature['strand'],
                    'gene_name': feature['attrs'].get('gene_name', ''),
                    'gene_biotype': feature['attrs'].get('gene_biotype', ''),
                    'exons': [],
                    'cds': [],
                    'utr_5': [],
                    'utr_3': [],
                    'start_codon': [],
                    'stop_codon': []
                }

            if feature['feature'] == 'exon':
                genes[gene_id]['exons'].append({
                    'start': feature['start'],
                    'end': feature['end'],
                    'strand': feature['strand'],
                    'attrs': feature['attrs']
                })
            elif feature['feature'] == 'CDS':
                genes[gene_id]['cds'].append({
                    'start': feature['start'],
                    'end': feature['end'],
                    'strand': feature['strand']
                })
            elif feature['feature'] == 'five_prime_utr':
                genes[gene_id]['utr_5'].append({
                    'start': feature['start'],
                    'end': feature['end'],
                    'strand': feature['strand']
                })
            elif feature['feature'] == 'three_prime_utr':
                genes[gene_id]['utr_3'].append({
                    'start': feature['start'],
                    'end': feature['end'],
                    'strand': feature['strand']
                })
            elif feature['feature'] == 'start_codon':
                genes[gene_id]['start_codon'].append({
                    'start': feature['start'],
                    'end': feature['end'],
                    'strand': feature['strand']
                })
            elif feature['feature'] == 'stop_codon':
                genes[gene_id]['stop_codon'].append({
                    'start': feature['start'],
                    'end': feature['end'],
                    'strand': feature['strand']
                })

        for gene_id, gene in genes.items():
            all_features = gene['exons'] + gene['cds'] + gene['utr_5'] + gene['utr_3']
            if all_features:
                gene['start'] = min(f['start'] for f in all_features)
                gene['end'] = max(f['end'] for f in all_features)
            else:
                continue

        result = [gene for gene in genes.values() if 'start' in gene]
        result.sort(key=lambda g: g['start'])

        return result

    def _merge_overlapping_exons(self, exons: List[Dict]) -> List[Dict]:
        """
        合并重叠的外显子
        参考 pyGenomeTracks readGtf.py 的实现
        """
        if not exons:
            return []

        exons_sorted = sorted(exons, key=lambda e: e['start'])

        merged = []
        current = exons_sorted[0].copy()

        for exon in exons_sorted[1:]:
            if exon['start'] <= current['end']:
                current['end'] = max(current['end'], exon['end'])
            else:
                merged.append(current)
                current = exon.copy()

        merged.append(current)
        return merged

    def _read_bed(self) -> List[Dict[str, Any]]:
        """读取BED文件"""
        import gzip

        data = []
        open_func = gzip.open if self.file_path.endswith('.gz') else open
        mode = 'rt'

        with open_func(self.file_path, mode) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split('\t')
                if len(parts) < 3:
                    continue

                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                name = parts[3] if len(parts) > 3 else ''
                score = float(parts[4]) if len(parts) > 4 and parts[4] != '.' else 0
                strand = parts[5] if len(parts) > 5 else '+'

                data.append({
                    'chrom': chrom,
                    'start': start,
                    'end': end,
                    'name': name,
                    'score': score,
                    'strand': strand
                })

        return data

    def plot(self, ax, region: GenomeRange):
        """
        绘制track - 借鉴NeoLoopFinder的直接matplotlib调用

        Args:
            ax: matplotlib axes
            region: 基因组区域
        """
        if self.track_type == 'bigwig':
            self._plot_bigwig(ax, region)
        elif self.track_type == 'gtf':
            self._plot_gtf(ax, region)
        elif self.track_type == 'bed':
            self._plot_bed(ax, region)

    def _plot_bigwig(self, ax, region: GenomeRange):
        """绘制BigWig数据 - 借鉴NeoLoopFinder"""
        try:
            scores_raw = self.bw.stats(
                region.chrom,
                region.start,
                region.end,
                nBins=self.config.number_of_bins,
                type=self.config.summary_method
            )
            scores = np.array(scores_raw, dtype=float)
        except Exception as e:
            self.log.warning(f"Failed to read BigWig data: {e}")
            return

        scores = np.nan_to_num(scores, nan=0.0)

        # X轴坐标 - 使用相对坐标（0-1范围）避免极大数值问题
        x = np.linspace(0, 1, len(scores))

        # 绘制 (借鉴NeoLoopFinder)
        if self.config.plot_type == 'fill':
            ax.fill_between(
                x, scores,
                color=self.config.color,
                alpha=self.config.alpha,
                edgecolor='none'
            )
        elif self.config.plot_type == 'line':
            ax.plot(
                x, scores,
                color=self.config.color,
                linewidth=self.config.line_width,
                alpha=self.config.alpha
            )
        elif self.config.plot_type == 'points':
            ax.scatter(
                x, scores,
                c=self.config.color,
                alpha=self.config.alpha,
                s=1
            )

        ax.set_xlim(0, 1)

        current_ylim = ax.get_ylim()

        if self.config.min_value is not None and self.config.max_value is not None:
            ax.set_ylim(self.config.min_value, self.config.max_value)
        elif self.config.min_value is not None:
            ax.set_ylim(self.config.min_value, current_ylim[1])
        elif self.config.max_value is not None:
            ax.set_ylim(current_ylim[0], self.config.max_value)

    def _plot_gtf(self, ax, region: GenomeRange):
        """绘制GTF基因 - 基于pyGenomeTracks flybase样式设计
        遵循pyGenomeTracks的设计规范
        """
        from matplotlib.patches import Rectangle, Polygon

        genes_in_region = [
            g for g in self.interval_data
            if g['chrom'] == region.chrom and
               g['end'] > region.start and
               g['start'] < region.end
        ]

        if not genes_in_region:
            return

        y_pos = 0
        row_scale = 2.3  # pyGenomeTracks标准行间距
        max_genes_per_row = 7

        for idx, gene in enumerate(genes_in_region):
            # 每组基因复用相同的纵坐标。
            if idx > 0 and idx % max_genes_per_row == 0:
                y_pos = 0
            
            gene_name = self._get_preferred_gene_name(gene) if self.config.labels else f"gene_{idx}"
            print(f"  [DEBUG GTF] idx={idx}, gene={gene_name}, y_pos={y_pos:.2f}, row={idx // max_genes_per_row}")
            
            start_rel = (gene['start'] - region.start) / (region.end - region.start)
            end_rel = (gene['end'] - region.start) / (region.end - region.start)

            gene_height = 1.0
            half_height = gene_height / 2

            # 遵循pyGenomeTracks: color_backbone, linewidth, zorder=-1
            ax.plot([start_rel, end_rel], [y_pos + half_height, y_pos + half_height],
                    color=self.config.color_backbone,
                    linewidth=self.config.line_width,
                    zorder=-1)

            # pyGenomeTracks使用_split_bed_to_blocks方法
            # 我们模拟这个过程，将exons分成coding和UTR区块
            blocks = self._split_gene_to_blocks(gene, region)

            if blocks:
                # 负链反向排列，使箭头指向转录方向。
                if gene['strand'] == '-':
                    blocks = blocks[::-1]

                last_block = blocks.pop()
                self._draw_block_with_arrow(ax, last_block, y_pos, gene_height,
                                          gene['strand'], region_length=1.0)

                for block in blocks:
                    self._draw_block_rectangle(ax, block, y_pos, gene_height)

            if self.config.labels:
                gene_name = self._get_preferred_gene_name(gene)
                if gene_name:
                    ax.text(
                        end_rel + 0.01,
                        y_pos + half_height,
                        gene_name,
                        fontsize=self.config.fontsize,
                        va='center',
                        ha='left',
                        fontstyle=self.config.fontstyle if hasattr(self.config, 'fontstyle') else 'normal'
                    )

            y_pos += row_scale

        print(f"  [DEBUG GTF] Final y_pos={y_pos:.2f}, max_genes_per_row={max_genes_per_row}, ylim={-0.5} to {y_pos:.2f}")

        ax.set_xlim(0, 1)
        # 给最后一行基因留出完整的行距和高度。
        ax.set_ylim(-0.5, y_pos + row_scale + gene_height)

    def _split_gene_to_blocks(self, gene, region):
        """将基因分割成coding和UTR区块 - 参考pyGenomeTracks _split_bed_to_blocks"""
        blocks = []

        if 'exons' in gene and gene['exons']:
            for exon in gene['exons']:
                exon_start = (exon['start'] - region.start) / (region.end - region.start)
                exon_end = (exon['end'] - region.start) / (region.end - region.start)

                if exon_end <= 0 or exon_start >= 1:
                    continue

                exon_start = max(0, exon_start)
                exon_end = min(1, exon_end)

                cds_in_exon = False
                cds_start_in_exon = exon_start
                cds_end_in_exon = exon_end

                if 'cds' in gene:
                    for cds in gene['cds']:
                        cds_start = (cds['start'] - region.start) / (region.end - region.start)
                        cds_end = (cds['end'] - region.start) / (region.end - region.start)

                        if cds_start < exon_end and cds_end > exon_start:
                            cds_in_exon = True
                            # 分割exon为UTR和CDS部分
                            if cds_start > exon_start:
                                blocks.append({
                                    'start': exon_start,
                                    'end': cds_start,
                                    'type': 'UTR',
                                    'color': self.config.color_utr
                                })
                            blocks.append({
                                'start': max(exon_start, cds_start),
                                'end': min(exon_end, cds_end),
                                'type': 'coding',
                                'color': self.config.color
                            })
                            if cds_end < exon_end:
                                blocks.append({
                                    'start': cds_end,
                                    'end': exon_end,
                                    'type': 'UTR',
                                    'color': self.config.color_utr
                                })
                            break

                if not cds_in_exon:
                    # 整个exon都是UTR或未知类型
                    block_type = 'UTR'
                    color = self.config.color_utr

                    if 'start_codon' in gene:
                        for codon in gene['start_codon']:
                            if codon['start'] >= exon['start'] and codon['end'] <= exon['end']:
                                block_type = 'start_codon'
                                color = '#00FF00'
                                break

                    if 'stop_codon' in gene and block_type == 'UTR':
                        for codon in gene['stop_codon']:
                            if codon['start'] >= exon['start'] and codon['end'] <= exon['end']:
                                block_type = 'stop_codon'
                                color = '#FF0000'
                                break

                    blocks.append({
                        'start': exon_start,
                        'end': exon_end,
                        'type': block_type,
                        'color': color
                    })

        return blocks

    def _draw_block_with_arrow(self, ax, block, y_pos, gene_height, strand, region_length=1.0):
        """绘制带箭头的区块 - 参考pyGenomeTracks draw_gene_with_introns_flybase_style"""
        from matplotlib.patches import Polygon

        # 参考pyGenomeTracks: self.current_small_relative = self.properties['arrowhead_fraction'] * (end_region - start_region)
        arrowhead_length = self.config.arrowhead_fraction * region_length
        if self.config.arrowhead_included:
            arrowhead_length = min(arrowhead_length, (block['end'] - block['start']) / 2)

        if block['type'] == 'UTR':
            height = gene_height * self.config.height_utr
            y0 = y_pos + (gene_height - height) / 2
            color = block['color']
        else:
            height = gene_height
            y0 = y_pos
            color = block['color']

        # 绘制箭头 - 遵循BED约定
        if strand != '.':
            if strand == '+':
                x0 = block['start']
                x1 = block['end']
                x2 = block['end'] + arrowhead_length

                vertices = [
                    (x0, y0),
                    (x0, y0 + height),
                    (x1, y0 + height),
                    (x2, y0 + height / 2),
                    (x1, y0)
                ]
            else:
                x0 = block['start'] - arrowhead_length
                x1 = block['start']
                x2 = block['end']

                vertices = [
                    (x0, y0 + height / 2),
                    (x1, y0 + height),
                    (x2, y0 + height),
                    (x2, y0),
                    (x1, y0)
                ]

            polygon = Polygon(vertices, closed=True, fill=True,
                            facecolor=color,
                            edgecolor=self.config.border_color,
                            linewidth=self.config.line_width,
                            alpha=self.config.alpha)
            ax.add_patch(polygon)

    def _draw_block_rectangle(self, ax, block, y_pos, gene_height):
        """绘制矩形区块 - 参考pyGenomeTracks"""
        from matplotlib.patches import Rectangle

        if block['type'] == 'UTR':
            height = gene_height * self.config.height_utr
            y0 = y_pos + (gene_height - height) / 2
        else:
            height = gene_height
            y0 = y_pos

        rect = Rectangle(
            (block['start'], y0),
            block['end'] - block['start'],
            height=height,
            facecolor=block['color'],
            edgecolor=self.config.border_color,
            linewidth=self.config.line_width,
            alpha=self.config.alpha
        )
        ax.add_patch(rect)

    def _get_preferred_gene_name(self, gene):
        """获取首选的基因名 - 参考pyGenomeTracks prefered_name"""
        if self.config.prefered_name == 'transcript_name':
            if 'transcripts' in gene and gene['transcripts']:
                transcript = gene['transcripts'][0]
                if 'transcript_name' in transcript.get('attrs', {}):
                    return transcript['attrs']['transcript_name']
            return gene.get('gene_name', gene.get('gene_id', ''))
        else:
            return gene.get('gene_name', gene.get('gene_id', ''))

    def _adjust_color(self, color: str, factor: float) -> str:
        """
        调整颜色亮度
        参考 pyGenomeTracks 的颜色处理
        """
        import matplotlib.colors as mcolors
        try:
            rgb = mcolors.to_rgb(color)
            rgb_adjusted = tuple(factor * c for c in rgb)
            return mcolors.to_hex(rgb_adjusted)
        except:
            return color

    def _plot_bed(self, ax, region: GenomeRange):
        """绘制BED区间"""
        from matplotlib.patches import Rectangle

        intervals_in_region = [
            i for i in self.interval_data
            if i['chrom'] == region.chrom and
               i['end'] > region.start and
               i['start'] < region.end
        ]

        if not intervals_in_region:
            return

        y_pos = 0
        for interval in intervals_in_region:
            start_rel = (interval['start'] - region.start) / (region.end - region.start)
            end_rel = (interval['end'] - region.start) / (region.end - region.start)

            rect = Rectangle(
                (start_rel, y_pos),
                end_rel - start_rel,
                height=1.0,
                facecolor=self.config.color,
                edgecolor='black',
                linewidth=0.5,
                alpha=self.config.alpha
            )
            ax.add_patch(rect)

            if self.config.labels and interval['name']:
                ax.text(
                    start_rel,
                    y_pos + 1.5,
                    interval['name'],
                    fontsize=self.config.fontsize,
                    va='bottom'
                )

            y_pos += 2.5

        ax.set_xlim(0, 1)
        ax.set_ylim(-1, y_pos)


def calculate_track_layout(
    n_tracks: int,
    total_width_cm: float,
    total_height_cm: float,
    width: float,
    left_margin: float,
    right_margin: float,
    track_heights: List[float],
    margin_top: float = 0.8,
    margin_bottom: float = 1.2
) -> List[tuple]:
    """
    计算每个track的布局位置 - 独立布局函数

    参数:
        n_tracks: track数量
        total_width_cm: 总宽度（cm）
        total_height_cm: 总高度（cm）
        width: 主绘图区宽度（cm）
        left_margin: 左侧留白（cm）
        right_margin: 右侧留白（cm）
        track_heights: 每个track的高度列表（cm）
        margin_top: 顶部边距（cm）
        margin_bottom: 底部边距（cm，用于容纳x轴标签）

    返回:
        List[tuple]: 每个track的布局信息 (x_left, y_bottom, x_width, y_height)
    """
    x_left = left_margin / total_width_cm
    x_width = width / total_width_cm

    axes_layout = []
    for i in range(n_tracks):
        # track 0在顶部，track 1在中间，track 2在底部
        y_bottom = (margin_top + sum(track_heights[:i])) / total_height_cm
        y_height = track_heights[i] / total_height_cm

        axes_layout.append((x_left, y_bottom, x_width, y_height))

    return axes_layout


def plot_bw_tracks(
    tracks: List[SimpleTrack],
    region: GenomeRange,
    output: Optional[str] = None,
    width: Optional[float] = None,
    left_margin: float = 0.8,
    right_margin: float = 1.6,
    track_heights: Optional[List[float]] = None,
    dpi: int = 300,
    **kwargs
):
    """
    BigWig轨道绘图API - 专门处理BigWig文件

    此函数专门用于绘制BigWig轨道（信号强度数据），会自动：
    - 显示Y轴刻度和数值
    - 处理min_value和max_value
    - 添加坐标标签

    参数:
        tracks: SimpleTrack对象列表（BigWig类型）
        region: 基因组区域
        output: 输出文件路径 (可选)
        width: 用户指定的主绘图区域宽度（cm）
        left_margin: 左侧留白宽度（cm），用于y轴、y轴刻度、tracks的title
        right_margin: 右侧留白宽度（cm）
        track_heights: 每个track的高度列表（cm），如果不指定则默认为每个1cm
        dpi: 图像分辨率（默认300 DPI）
    """
    # 按从下到上的顺序绘图，使第一条轨道位于顶部。
    tracks = tracks[::-1]

    if track_heights is None:
        track_heights = [1.0] * len(tracks)
    total_track_height = sum(track_heights)
    margin_top = 0.8
    margin_bottom = 1.2
    total_height_cm = total_track_height + margin_top + margin_bottom

    if width is None:
        width = 5.0
    total_width_cm = width + left_margin + right_margin

    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 5

    # 注意：matplotlib的figsize参数是英寸，需要转换
    cm_to_inch = 1 / 2.54
    fig = plt.figure(figsize=(total_width_cm * cm_to_inch, total_height_cm * cm_to_inch))

    axes_layout = calculate_track_layout(
        n_tracks=len(tracks),
        total_width_cm=total_width_cm,
        total_height_cm=total_height_cm,
        width=width,
        left_margin=left_margin,
        right_margin=right_margin,
        track_heights=track_heights,
        margin_top=margin_top,
        margin_bottom=margin_bottom
    )

    axes = []
    for layout in axes_layout:
        ax = fig.add_axes(layout)
        axes.append(ax)

    for track_idx, (track, ax) in enumerate(zip(tracks, axes)):
        track.plot(ax, region)

        if track.config.name:
            track_name = track.config.name
        else:
            track_name = track.config.file.split('/')[-1] if hasattr(track.config, 'file') else f'Track {track_idx + 1}'

        ylim = ax.get_ylim()
        y_center = (ylim[0] + ylim[1]) / 2

        ax.text(
            1.02,
            0.5,
            track_name,
            fontsize=5,
            ha='left',
            va='center',
            transform=ax.transAxes
        )

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        track_config = track.config

        if track.track_type == 'gtf':
            ax.spines['left'].set_visible(False)
            ax.set_yticks([])

            ax.set_ylim(-0.3, 1.5)

        else:
            ax.spines['left'].set_visible(True)

            ylim = ax.get_ylim()
            y_min, y_max = ylim

            has_custom_range = track_config.min_value is not None or track_config.max_value is not None

            new_min = track_config.min_value if track_config.min_value is not None else y_min
            new_max = track_config.max_value if track_config.max_value is not None else y_max

            if not has_custom_range:
                y_range = y_max - y_min
                y_padding = y_range * 0.2

                # 非负信号只在上方留白，保留零基线。
                if y_min >= 0:
                    new_min = y_min
                    new_max = y_max + y_padding
                else:
                    new_min = y_min - y_padding
                    new_max = y_max + y_padding

            ax.set_ylim(new_min, new_max)

            ax.set_yticks([new_min, new_max])
            ax.tick_params(axis='y', which='major', length=3, labelsize=5, left=True, labelleft=False)

            y_range = new_max - new_min
            y_offset = y_range * 0.2

            label_y_min = new_min + y_offset
            ax.text(
                -0.05,
                label_y_min,
                format_y_axis_value(new_min),
                ha='right', va='center',
                fontsize=5,
                color='black',
                transform=ax.get_yaxis_transform()
            )

            label_y_max = new_max - y_offset
            ax.text(
                -0.05,
                label_y_max,
                format_y_axis_value(new_max),
                ha='right', va='center',
                fontsize=5,
                color='black',
                transform=ax.get_yaxis_transform()
            )

        ax.set_xticks([])
        ax.set_xlabel('')

        # 注意：由于tracks列表被倒序处理，track_idx=0对应最下方的track
        if track_idx == 0:
            ylim = ax.get_ylim()
            ymin, ymax = ylim

            add_coordinate_labels_for_tracks(
                ax=ax,
                xmin=0, xmax=1,
                ymin=ymin, ymax=ymax,
                start_pos=region.start,
                end_pos=region.end,
                chrom=region.chrom,
                fontsize=5,
                offset_ratio=0.2
            )

    plt.subplots_adjust(hspace=0.2)

    if output:
        from pathlib import Path
        output_path = Path(output)

        png_path = output_path.with_suffix('.png')
        # 使用bbox_inches=None保持精确的尺寸控制
        plt.savefig(png_path, dpi=dpi, bbox_inches=None)
        print(f"✓ Saved PNG: {png_path}")

        svg_path = output_path.with_suffix('.svg')
        plt.savefig(svg_path, bbox_inches=None)
        print(f"✓ Saved SVG: {svg_path}")

        plt.close()
    else:
        plt.show()


def add_gtf_legend(ax, fontsize=7, framealpha=0.8):
    """
    为GTF track添加图例

    参数:
        ax: matplotlib的axes对象
        fontsize: 图例字体大小
        framealpha: 图例背景透明度
    """
    import matplotlib.pyplot as plt

    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor='#2E86AB', edgecolor='black', label='Exon'),
        plt.Rectangle((0, 0), 1, 1, facecolor='#1B4F72', edgecolor='black', label='CDS'),
        plt.Rectangle((0, 0), 1, 1, facecolor='#CCCCCC', edgecolor='black', label='UTR')
    ]

    ax.legend(
        handles=legend_elements,
        loc='upper left',
        fontsize=fontsize,
        framealpha=framealpha
    )


def plot_gtf_tracks(
    tracks: List[SimpleTrack],
    region: GenomeRange,
    output: Optional[str] = None,
    width: Optional[float] = None,
    left_margin: float = 0.8,
    right_margin: float = 1.6,
    track_heights: Optional[List[float]] = None,
    dpi: int = 300,
    gene_name_offset: Optional[float] = None,  # gene名字距离基因的距离 (相对于axes的偏移)
    gene_name_vertical: Optional[float] = None,  # gene名字垂直位置 (0-1, 0.5是中间)
    **kwargs
):
    """
    GTF轨道绘图API - 专门处理GTF文件

    此函数专门用于绘制GTF轨道（基因结构数据），会自动：
    - 隐藏Y轴（基因结构是分类特征，不是数值）
    - 添加网格
    - 设置合适的坐标轴范围
    - 可选显示gene name（通过gene_name_offset和gene_name_vertical参数控制）

    参数:
        tracks: SimpleTrack对象列表（GTF类型）
        region: 基因组区域
        output: 输出文件路径 (可选)
        width: 用户指定的主绘图区域宽度（cm）
        left_margin: 左侧留白宽度（cm）
        right_margin: 右侧留白宽度（cm）
        track_heights: 每个track的高度列表（cm），如果不指定则默认为每个1cm
        dpi: 图像分辨率（默认300 DPI）
        gene_name_offset: gene名字距离基因的距离（相对于axes的x轴偏移，可选）
        gene_name_vertical: gene名字的垂直位置（0-1，可选）
    """
    tracks = tracks[::-1]

    if track_heights is None:
        track_heights = [1.0] * len(tracks)
    total_track_height = sum(track_heights)
    margin_top = 0.8
    margin_bottom = 1.2
    total_height_cm = total_track_height + margin_top + margin_bottom

    if width is None:
        width = 5.0
    total_width_cm = width + left_margin + right_margin

    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 5

    cm_to_inch = 1 / 2.54
    fig = plt.figure(figsize=(total_width_cm * cm_to_inch, total_height_cm * cm_to_inch))

    axes_layout = calculate_track_layout(
        n_tracks=len(tracks),
        total_width_cm=total_width_cm,
        total_height_cm=total_height_cm,
        width=width,
        left_margin=left_margin,
        right_margin=right_margin,
        track_heights=track_heights,
        margin_top=margin_top,
        margin_bottom=margin_bottom
    )

    axes = []
    for layout in axes_layout:
        ax = fig.add_axes(layout)
        axes.append(ax)

    for track_idx, (track, ax) in enumerate(zip(tracks, axes)):
        track.plot(ax, region)

        ax.grid(True, axis='x', alpha=0.2)

        ax.spines['left'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_yticks([])

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.3, 1.5)

        if gene_name_offset is not None or gene_name_vertical is not None:
            track_name = track.config.name if track.config.name else None
            if track_name:
                offset = gene_name_offset if gene_name_offset is not None else 1.02
                vertical = gene_name_vertical if gene_name_vertical is not None else 0.5

                ax.text(
                    offset,
                    vertical,
                    track_name,
                    fontsize=5,
                    ha='left',
                    va='center',
                    transform=ax.transAxes
                )

        ax.set_xticks([])
        ax.set_xlabel('')

    # 注意：由于tracks列表被倒序处理，track_idx=0对应最下方的track
    bottom_ax = axes[0]
    ylim = bottom_ax.get_ylim()
    ymin, ymax = ylim

    add_coordinate_labels_for_tracks(
        ax=bottom_ax,
        xmin=0, xmax=1,
        ymin=ymin, ymax=ymax,
        start_pos=region.start,
        end_pos=region.end,
        chrom=region.chrom,
        fontsize=5,
        offset_ratio=0.2
    )

    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        png_path = output_path.with_suffix('.png')
        plt.savefig(png_path, dpi=dpi, bbox_inches=None)
        print(f"✓ Saved PNG: {png_path}")

        svg_path = output_path.with_suffix('.svg')
        plt.savefig(svg_path, bbox_inches=None)
        print(f"✓ Saved SVG: {svg_path}")

        plt.close()
    else:
        plt.show()


def plot_bed_tracks(
    tracks: List[SimpleTrack],
    region: GenomeRange,
    output: Optional[str] = None,
    width: Optional[float] = None,
    left_margin: float = 0.8,
    right_margin: float = 1.6,
    track_heights: Optional[List[float]] = None,
    dpi: int = 300,
    **kwargs
):
    """
    BED轨道绘图API - 专门处理BED文件

    此函数专门用于绘制BED轨道（区间数据），类似于GTF但更简单，会自动：
    - 隐藏Y轴（区间是分类特征，不是数值）
    - 添加网格
    - 设置合适的坐标轴范围

    参数:
        tracks: SimpleTrack对象列表（BED类型）
        region: 基因组区域
        output: 输出文件路径 (可选)
        width: 用户指定的主绘图区域宽度（cm）
        left_margin: 左侧留白宽度（cm）
        right_margin: 右侧留白宽度（cm）
        track_heights: 每个track的高度列表（cm），如果不指定则默认为每个1cm
        dpi: 图像分辨率（默认300 DPI）
    """
    tracks = tracks[::-1]

    if track_heights is None:
        track_heights = [1.0] * len(tracks)
    total_track_height = sum(track_heights)
    margin_top = 0.8
    margin_bottom = 1.2
    total_height_cm = total_track_height + margin_top + margin_bottom

    if width is None:
        width = 5.0
    total_width_cm = width + left_margin + right_margin

    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 5

    cm_to_inch = 1 / 2.54
    fig = plt.figure(figsize=(total_width_cm * cm_to_inch, total_height_cm * cm_to_inch))

    axes_layout = calculate_track_layout(
        n_tracks=len(tracks),
        total_width_cm=total_width_cm,
        total_height_cm=total_height_cm,
        width=width,
        left_margin=left_margin,
        right_margin=right_margin,
        track_heights=track_heights,
        margin_top=margin_top,
        margin_bottom=margin_bottom
    )

    axes = []
    for layout in axes_layout:
        ax = fig.add_axes(layout)
        axes.append(ax)

    for track_idx, (track, ax) in enumerate(zip(tracks, axes)):
        track.plot(ax, region)

        ax.grid(True, axis='x', alpha=0.2)

        ax.spines['left'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_yticks([])

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.3, 1.5)

        if track.config.name:
            track_name = track.config.name
        else:
            track_name = track.config.file.split('/')[-1] if hasattr(track.config, 'file') else f'Track {track_idx + 1}'

        ylim = ax.get_ylim()
        y_center = (ylim[0] + ylim[1]) / 2

        ax.text(
            1.02,
            0.5,
            track_name,
            fontsize=5,
            ha='left',
            va='center',
            transform=ax.transAxes
        )

        ax.set_xticks([])
        ax.set_xlabel('')

    # 注意：由于tracks列表被倒序处理，track_idx=0对应最下方的track
    bottom_ax = axes[0]
    ylim = bottom_ax.get_ylim()
    ymin, ymax = ylim

    add_coordinate_labels_for_tracks(
        ax=bottom_ax,
        xmin=0, xmax=1,
        ymin=ymin, ymax=ymax,
        start_pos=region.start,
        end_pos=region.end,
        chrom=region.chrom,
        fontsize=5,
        offset_ratio=0.2
    )

    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        png_path = output_path.with_suffix('.png')
        plt.savefig(png_path, dpi=dpi, bbox_inches=None)
        print(f"✓ Saved PNG: {png_path}")

        svg_path = output_path.with_suffix('.svg')
        plt.savefig(svg_path, bbox_inches=None)
        print(f"✓ Saved SVG: {svg_path}")

        plt.close()
    else:
        plt.show()


def plot_mixed_tracks(
    tracks: List[SimpleTrack],
    region: GenomeRange,
    output: Optional[str] = None,
    width: Optional[float] = None,
    left_margin: float = 0.8,
    right_margin: float = 1.6,
    track_heights: Optional[List[float]] = None,
    dpi: int = 300,
    **kwargs
):
    """
    混合类型轨道绘图API - 专门处理多种类型混合的tracks

    此函数专门用于绘制混合类型的tracks（BigWig + GTF + BED），会根据每个track的类型
    自动选择正确的绘制方法，并确保所有tracks在同一个figure中正确显示。

    注意：此函数使用与plot_bw_tracks和plot_gtf_tracks相同的精确布局方法，
    确保绘图风格的一致性。

    参数:
        tracks: SimpleTrack对象列表
        region: GenomeRange对象，指定要绘制的基因组区域
        output: 输出文件路径（可选）
        width: 图像宽度（可选）
        left_margin: 左边距，默认0.8
        right_margin: 右边距，默认1.6
        track_heights: 每个track的高度列表（可选）
        dpi: 图像DPI，默认300
        **kwargs: 其他绘图参数

    返回:
        无，直接保存图像或显示
    """
    tracks = tracks[::-1]
    # 轨道高度与轨道顺序一起反转。
    if track_heights is not None:
        track_heights = track_heights[::-1]

    # 注意：所有参数（min_value, max_value等）已经在_build_tracks_params_matrix中
    # 设置到track.config中，会随着tracks的倒序而自动同步，无需额外处理

    if width is None:
        width = 5.0

    if track_heights is None:
        track_heights = [1.0] * len(tracks)
    elif len(track_heights) != len(tracks):
        raise ValueError(f"track_heights length ({len(track_heights)}) must match tracks length ({len(tracks)})")

    total_track_height = sum(track_heights)
    margin_top = 0.8
    margin_bottom = 1.2
    total_height_cm = total_track_height + margin_top + margin_bottom

    total_width_cm = width + left_margin + right_margin

    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 5

    cm_to_inch = 1 / 2.54
    fig = plt.figure(figsize=(total_width_cm * cm_to_inch, total_height_cm * cm_to_inch))

    axes_layout = calculate_track_layout(
        n_tracks=len(tracks),
        total_width_cm=total_width_cm,
        total_height_cm=total_height_cm,
        width=width,
        left_margin=left_margin,
        right_margin=right_margin,
        track_heights=track_heights,
        margin_top=margin_top,
        margin_bottom=margin_bottom
    )

    axes = []
    for layout in axes_layout:
        ax = fig.add_axes(layout)
        axes.append(ax)

    for track_idx, (track, ax) in enumerate(zip(tracks, axes)):
        track.plot(ax, region)

        # 只有在用户明确提供了name（非None）时才显示标题
        if track.config.name is not None:
            track_name = track.config.name
        else:
            track_name = None

        ylim = ax.get_ylim()
        y_center = (ylim[0] + ylim[1]) / 2

        if track_name is not None:
            ax.text(
                1.02,
                0.5,
                track_name,
                fontsize=5,
                ha='left',
                va='center',
                transform=ax.transAxes
            )

        track_type = track.config.type

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        if track_type == 'bigwig':
            ax.spines['left'].set_visible(True)

            ax.grid(True, axis='y', alpha=0.2)

            ylim = ax.get_ylim()
            y_min, y_max = ylim

            has_custom_range = track.config.min_value is not None or track.config.max_value is not None

            new_min = track.config.min_value if track.config.min_value is not None else y_min
            new_max = track.config.max_value if track.config.max_value is not None else y_max

            if not has_custom_range:
                y_range = y_max - y_min
                y_padding = y_range * 0.2

                # 非负信号只在上方留白，保留零基线。
                if y_min >= 0:
                    new_min = y_min
                    new_max = y_max + y_padding
                else:
                    new_min = y_min - y_padding
                    new_max = y_max + y_padding

            ax.set_ylim(new_min, new_max)

            ax.set_yticks([new_min, new_max])
            ax.tick_params(axis='y', which='major', length=3, labelsize=5, left=True, labelleft=False)

            y_range = new_max - new_min
            y_offset = y_range * 0.2

            label_y_min = new_min + y_offset
            ax.text(
                -0.05,
                label_y_min,
                format_y_axis_value(new_min),
                ha='right', va='center',
                fontsize=5,
                color='black',
                transform=ax.get_yaxis_transform()
            )

            label_y_max = new_max - y_offset
            ax.text(
                -0.05,
                label_y_max,
                format_y_axis_value(new_max),
                ha='right', va='center',
                fontsize=5,
                color='black',
                transform=ax.get_yaxis_transform()
            )

        elif track_type == 'gtf':
            ax.spines['left'].set_visible(False)
            ax.set_yticks([])

            # 保留 _plot_gtf 按基因行数设置的范围。
            current_ylim = ax.get_ylim()
            if current_ylim[1] <= 2.0:
                pass
            
            ax.grid(True, axis='x', alpha=0.2)

        elif track_type == 'bed':
            ax.spines['left'].set_visible(False)
            ax.set_yticks([])

            ax.set_ylim(-0.3, 1.5)

            ax.grid(True, axis='x', alpha=0.2)

        else:
            raise ValueError(f"Unsupported track type: {track_type}")

        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_xlabel('')

    # 注意：由于tracks列表被倒序处理，track_idx=0对应最下方的track
    bottom_ax = axes[0]
    ylim = bottom_ax.get_ylim()
    ymin, ymax = ylim

    add_coordinate_labels_for_tracks(
        ax=bottom_ax,
        xmin=0, xmax=1,
        ymin=ymin, ymax=ymax,
        start_pos=region.start,
        end_pos=region.end,
        chrom=region.chrom,
        fontsize=5,
        offset_ratio=0.2
    )

    if output:
        from pathlib import Path
        output_path = Path(output)

        png_path = output_path.with_suffix('.png')
        # 使用bbox_inches=None保持精确的尺寸控制
        plt.savefig(png_path, dpi=dpi, bbox_inches=None)
        print(f"✓ Saved PNG: {png_path}")

        svg_path = output_path.with_suffix('.svg')
        plt.savefig(svg_path, bbox_inches=None)
        print(f"✓ Saved SVG: {svg_path}")

        plt.close()
    else:
        plt.show()


def format_y_axis_value(value: float) -> str:
    """
    格式化y轴标签显示 - 智能选择精度

    参数:
        value: y轴数值

    返回:
        str: 格式化后的字符串
    """
    abs_value = abs(value)

    if abs_value >= 1000:
        return f'{value:.0f}'
    elif abs_value >= 100:
        return f'{value:.1f}'
    elif abs_value >= 10:
        return f'{value:.2f}'
    else:
        return f'{value:.3f}'


def format_genomic_coord(pos: int) -> str:
    """
    格式化基因组坐标显示

    参数:
        pos: 基因组位置

    返回:
        格式化后的字符串（如：1.0 Mb, 500 kb, 1000）
    """
    if pos >= 1_000_000:
        return f"{pos / 1_000_000:.1f} Mb"
    elif pos >= 1_000:
        return f"{pos / 1_000:.0f} kb"
    else:
        return str(pos)


def create_track(file_path: str, track_type: Optional[str] = None, **kwargs) -> SimpleTrack:
    """
    工厂函数 - 自动检测文件类型

    参数:
        file_path: 文件路径
        track_type: track类型 (可选，自动检测)
        **kwargs: 配置参数

    返回:
        SimpleTrack对象
    """
    if track_type is None:
        file_path_str = str(file_path)
        ext = Path(file_path_str).suffix.lower()

        if ext in ['.bw', '.bigwig']:
            track_type = 'bigwig'
        elif ext in ['.gtf', '.gtf.gz']:
            track_type = 'gtf'
        elif ext in ['.bed', '.bed.gz']:
            track_type = 'bed'
        else:
            raise ValueError(
                f"无法自动检测文件类型: {file_path}\n"
                f"请在字典中明确指定 'type': 'bigwig'/'gtf'/'bed'\n"
                f"支持的扩展名: .bw, .bigwig, .gtf, .gtf.gz, .bed, .bed.gz"
            )

    return SimpleTrack(file_path, track_type, **kwargs)


def _process_tracks_dict_list(
    tracks_dict_list: List[dict],
    **kwargs
) -> tuple[List[SimpleTrack], dict]:
    """
    处理tracks字典列表 - 新推荐的API格式

    将字典列表格式的tracks转换为SimpleTrack对象列表

    参数:
        tracks_dict_list: tracks字典列表，每个字典包含一个track的配置
            例如: [{'file': 'file1.bw', 'color': 'blue', 'min_value': 0}, ...]
        **kwargs: 全局参数（不按track索引分配）

    返回:
        tuple: (tracks列表, 全局参数字典)
    """
    supported_params = {
        'file', 'type',
        'color', 'alpha', 'number_of_bins', 'summary_method',
        'plot_type', 'min_value', 'max_value', 'labels', 'fontsize', 'name',
        'gtf_style', 'border_color', 'color_utr', 'color_backbone',
        'color_arrow', 'line_width', 'height_utr', 'height_intron',
        'arrowhead_fraction', 'arrowhead_included', 'arrow_interval',
        'prefered_name'
    }

    tracks = []
    for track_dict in tracks_dict_list:
        if 'file' not in track_dict:
            raise ValueError("每个track字典必须包含'file'参数")

        file_path = track_dict['file']

        track_type = track_dict.get('type', None)
        track_kwargs = {}

        for param_name, param_value in track_dict.items():
            if param_name in ['file', 'type']:
                continue

            if param_name in supported_params:
                track_kwargs[param_name] = param_value
            else:
                # 为了向后兼容，我们忽略未知参数
                pass

        track = create_track(file_path, track_type, **track_kwargs)
        tracks.append(track)

    global_params = kwargs

    return tracks, global_params


def _build_tracks_params_matrix(
    file_paths: Optional[List[str]] = None,
    tracks: Optional[List[dict]] = None,
    track_type: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    names: Optional[List[str]] = None,
    track_heights: Optional[List[float]] = None,
    **kwargs
) -> tuple[List[SimpleTrack], dict]:
    """
    构建tracks参数矩阵 - 系统性的参数处理函数

    支持两种输入格式：
    1. 新推荐：tracks字典列表格式
    2. 传统：file_paths + 平行列表参数格式

    参数:
        file_paths: 文件路径列表（传统格式）
        tracks: tracks字典列表（新推荐格式）
        track_type: track类型列表
        colors: 颜色列表
        names: 名称列表
        track_heights: 高度列表
        **kwargs: 其他track参数 (如min_value, max_value, fontsize等)

    返回:
        tuple: (tracks列表, 全局参数字典)
    """
    if tracks is not None:
        # 新推荐格式：tracks字典列表
        return _process_tracks_dict_list(tracks, **kwargs)
    elif file_paths is not None:
        # 传统格式：file_paths + 平行列表参数
        return _process_traditional_params(
            file_paths=file_paths,
            track_type=track_type,
            colors=colors,
            names=names,
            track_heights=track_heights,
            **kwargs
        )
    else:
        raise ValueError("必须提供file_paths参数（传统格式）或tracks参数（新推荐格式）")


def _process_traditional_params(
    file_paths: List[str],
    track_type: Optional[List[str]],
    colors: Optional[List[str]],
    names: Optional[List[str]],
    track_heights: Optional[List[float]],
    **kwargs
) -> tuple[List[SimpleTrack], dict]:
    """
    处理传统格式的参数 - file_paths + 平行列表

    参数:
        file_paths: 文件路径列表
        track_type: track类型列表
        colors: 颜色列表
        names: 名称列表
        track_heights: 高度列表
        **kwargs: 其他track参数

    返回:
        tuple: (tracks列表, 全局参数字典)
    """
    supported_params = {
        'color', 'alpha', 'number_of_bins', 'summary_method',
        'plot_type', 'min_value', 'max_value', 'labels', 'fontsize', 'name',
        'gtf_style', 'border_color', 'color_utr', 'color_backbone',
        'color_arrow', 'line_width', 'height_utr', 'height_intron',
        'arrowhead_fraction', 'arrowhead_included', 'arrow_interval',
        'prefered_name'
    }

    # 逐轨分配列表参数，标量供所有轨道共用。
    track_params = {}
    for param_name in supported_params:
        if param_name in kwargs:
            param_value = kwargs[param_name]
            if isinstance(param_value, list):
                track_params[param_name] = param_value
            else:
                track_params[param_name] = param_value

    tracks = []
    for i, file_path in enumerate(file_paths):
        print(file_path)

        current_track_type = None
        if track_type is not None:
            if isinstance(track_type, list):
                if i < len(track_type):
                    current_track_type = track_type[i]
            else:
                current_track_type = track_type

        track_kwargs = {}

        if current_track_type:
            pass

        if colors and i < len(colors):
            track_kwargs['color'] = colors[i]

        if names and i < len(names):
            name_value = names[i]
            if name_value:
                track_kwargs['name'] = name_value

        for param_name, param_value in track_params.items():
            if param_name == 'name':
                continue

            if isinstance(param_value, list):
                if i < len(param_value):
                    track_kwargs[param_name] = param_value[i]
            else:
                track_kwargs[param_name] = param_value

        track = create_track(file_path, current_track_type, **track_kwargs)
        tracks.append(track)

    global_params = {}
    for param_name, param_value in kwargs.items():
        if param_name not in supported_params:
            global_params[param_name] = param_value

    return tracks, global_params


def add_coordinate_labels_for_tracks(ax, xmin, xmax, ymin, ymax, start_pos, end_pos, chrom, fontsize=5, offset_ratio=0.02):
    """
    为tracks添加坐标标签 - 借鉴add_coordinate_labels的设计

    参数:
        ax: matplotlib的axes对象
        xmin, xmax, ymin, ymax: 坐标轴范围
        start_pos, end_pos: 起始和结束位置（bp）
        chrom: 染色体号
        fontsize: 字体大小，默认5
        offset_ratio: 偏移比例，默认0.2
    """
    offset_axes = 0.05

    # 使用transform=ax.get_xaxis_transform()将标签放在axes底部
    ax.text(
        xmin, -offset_axes,
        format_genomic_coord(start_pos),
        va='top', ha='left', fontsize=fontsize,
        transform=ax.get_xaxis_transform()
    )
    ax.text(
        xmax, -offset_axes,
        format_genomic_coord(end_pos),
        va='top', ha='right', fontsize=fontsize,
        transform=ax.get_xaxis_transform()
    )

    ax.text(
        (xmin + xmax) / 2, -offset_axes,
        chrom,
        va='top', ha='center', fontsize=fontsize,
        transform=ax.get_xaxis_transform()
    )


def quick_plot(
    file_paths: Optional[List[str]] = None,
    tracks: Optional[List[dict]] = None,
    region: Optional[GenomeRange] = None,
    output: Optional[str] = None,
    track_type: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    names: Optional[List[str]] = None,
    width: Optional[float] = None,
    left_margin: float = 0.8,
    right_margin: float = 1.6,
    track_heights: Optional[List[float]] = None,
    dpi: int = 300,
    **kwargs
):
    """
    快速绘图 - 最简单的API

    系统性重构：所有tracks（包括单个）都使用plot_mixed_tracks处理，
    实现真正的统一架构和扩展性。

    支持两种输入格式：
    1. 新推荐：tracks字典列表格式（每个track的配置独立组织）
       ```python
       quick_plot(
           tracks=[
               {'file': 'genes.gtf', 'color': 'blue', 'name': 'Gene'},
               {'file': 'ctcf.bw', 'color': 'orange', 'min_value': 0, 'max_value': 100}
           ],
           region=region,
           output='output.png'
       )
       ```

    2. 传统：file_paths + 平行列表参数格式（保持向后兼容）
       ```python
       quick_plot(
           file_paths=['genes.gtf', 'ctcf.bw'],
           colors=['blue', 'orange'],
           min_value=[0],
           max_value=[100],
           region=region,
           output='output.png'
       )
       ```

    参数:
        file_paths: 文件路径列表（传统格式，向后兼容）
        tracks: tracks字典列表（新推荐格式，每个字典包含一个track的完整配置）
            例如: [{'file': 'file1.bw', 'color': 'blue', 'min_value': 0}, ...]
        region: 基因组区域（必需）
        output: 输出文件路径
        track_type: track类型列表 (可选，自动检测)
        colors: 颜色列表（传统格式）
        names: 自定义track名称列表（可选，显示在tracks右侧）
        width: 主绘图区域宽度（cm）
        left_margin: 左侧留白宽度（cm）
        right_margin: 右侧留白宽度（cm）
        track_heights: 每个track的高度列表（cm）
        dpi: 图像分辨率（默认300 DPI）
        **kwargs: 其他配置参数（包括GTF专用参数等）

    注意:
        - 必须提供region参数
        - 必须提供file_paths（传统格式）或tracks（新推荐格式）之一
        - tracks字典格式中，每个字典支持的所有参数：
          * 'file': 文件路径（必需）
          * 'type': track类型 'bigwig'/'gtf'/'bed'（可选，自动检测）
          * 'color': 颜色（可选，默认'blue'）
          * 'alpha': 透明度（可选，默认0.8）
          * 'min_value': 最小值（可选）
          * 'max_value': 最大值（可选）
          * 'name': 自定义track名称（可选）
          * 'fontsize': 字体大小（可选，默认5）
          * 以及其他TrackConfig支持的参数
    """
    if region is None:
        raise ValueError("必须提供region参数")

    tracks, global_params = _build_tracks_params_matrix(
        file_paths=file_paths,
        tracks=tracks,
        track_type=track_type,
        colors=colors,
        names=names,
        track_heights=track_heights,
        **kwargs
    )

    track_types = [track.track_type for track in tracks]
    print(f"Tracks detected: {track_types}")

    print("Using unified mixed tracks plotting function...")

    plot_mixed_tracks(
        tracks=tracks,
        region=region,
        output=output,
        width=width,
        left_margin=left_margin,
        right_margin=right_margin,
        track_heights=track_heights,
        dpi=dpi,
        **global_params
    )


# 向后兼容别名
plot_tracks = plot_bw_tracks

