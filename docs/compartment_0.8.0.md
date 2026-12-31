# Compartment：本机 cooltools 0.8.0 适配

本次适配针对本机修改版 cooltools 0.8.0 + cooler 0.12.1。
cooltools 版本号保留 0.8.0；这不是 Open2C 官方 0.8.0 发布。

## 与上游 0.2.0 的合并（2026-11-18）

已把上游 4 个提交（至 `1bcee1c`）合并进本机分支，同时保留本机 cooltools
0.8.0 适配。上游新增臂级视图（`view="arm"`、`build_arm_view_df`）、正特征值
提升（`eig_select="positive"`、`select_compartment_eigenvector`）和逐区域
棋盘/着丝粒 QC（`compartment_qc`）。为保持既有流程结果不变，本机默认值仍为：

- `view="chromosome"`；
- `eig_select="abs"`，不静默把 E2/E3 提为 E1；
- 未提供 `phasing_track`/FASTA 时不使用恒定 GC=0.5，A/B 标签保持
  `unassigned`；
- `sample_name=None` 时沿用不含样本名的旧文件名；显式传入 `sample_name`
  后才使用上游命名（如 `eigenvector.{sample}.{res}.tsv`）。

`compartment_qc.[sample.]{res}.tsv` 现在同时包含本机定向 QC 列（`backend`、
`solver_residual_max`、`*_phasing_spearman` 等）和上游逐区域 QC 列
（`n_A_blocks`、`max_block_frac`、`gc_corr`、`arm_purity` 等），按区域名合并。
统计区块时，缺失分箱会截断区块。弱信号分箱按最近的有效强信号分箱中心归类，
等距时选左侧。`max_block_frac` 是最长连续区块的碱基长度占整个区域长度的比例。
没有可靠定向时，区块仅表示 E1 的正负，不能据此指认生物学上的 A/B。
`write_qc=False` 时只保留本机定向 QC 列。显式使用 `eig_select="positive"`
时，特征值、特征向量和各分量的定向 QC 按区域同步重排。标签由选中的 E1 及其
定向相关性决定。`E1_source` 记录该分量在 cooltools 输出中的原始编号。

## 本地缓存和绘图（2026-12-23）

分辨率命名由 `cfizz.io.paths.resolution_label` 统一生成，例如 `500bp`、`2.5k`、
`25k`、`100k`、`1M`。O/E 缓存校验 Cooler 路径、文件大小、修改时间、组名、
染色体、分辨率、平衡模式、矩阵形状与 float32 数据摘要。缺少校验信息的旧缓存
首次使用时自动重算。不同平衡模式共用一个输出路径，切换时会重算并替换文件。
如果源文件内容发生变化但大小和修改时间未变，请设置 `force_recompute=True`。

`process_compartment` 和 `calculate_chromosome_data` 通过参数文件校验输入矩阵、组名、
参考序列或定向轨道、区域、求解器、分量数和 QC 设置，并核对四个输出表的 SHA-256。
任意文件损坏或条件变更时重新计算。返回表的 `attrs["compartment_cache_hit"]` 记录命中状态。
`force_recompute=True` 强制重算特征向量，`calculate_chromosome_data` 同时重算 O/E。
`examples/5_4_compartment_stability.py` 按染色体报告成对有效 bin 数、带符号的 E1 相关性和标签一致率。
`load_only=True` 可直接读取用户指定的已有结果。区域绘图选取与
左闭右开区间相交的所有 bin，并显示实际覆盖范围。E1 缺少坐标行时返回错误，
保留坐标但 E1 为 NaN 时在图上留空。

## 100 kb 与 25 kb 使用方式

```python
from cfizz.analyze.compartment import process_compartment

for resolution in (100_000, 25_000):
    eigenvectors = process_compartment(
        "sample.mcool", resolution,
        fasta_path="hg38.fa",       # 必须与样本的参考组装一致
        output_dir=f"compartment/{resolution}",
        backend="auto",
        n_eigs=3,
        random_state=0,
    )
```

输入也可以是单分辨率 `.cool` 或完整 Cooler URI。请求的分辨率必须真实存在，
函数不会插值或自行重采样。100 kb/25 kb 应由同一批原始计数精确汇总，并分别
平衡、定向和检查 QC。若原始数据只有 10 kb，不能通过整数汇总精确得到 25 kb。

可通过 `phasing_track` 提供四列 `chrom/start/end/value` 的生物学定向轨道，
其优先级高于 FASTA；数值增大应代表更接近 A-like 的参考特征。
轨道需与当前分辨率 bin 精确对齐。`view_df` 可指定染色体臂等分析区间，边界需
落在 bin 边界上；不同分辨率的区间应保持同一生物学范围。

## 精细度、数值与定向

- `backend="auto"` 在单区间至少 4000 bins 时使用稀疏计算，较小区间使用稠密计算。
  可用 `dense_threshold` 或显式 `backend` 调整。高密度矩阵不保证稀疏路径更快。
- 距离归一化、隐含零接触、裁剪和特征值加权定义保持一致；增加固定求解初值、
  收敛失败处理和特征方程残差校验。
- `min_bin_contacts=0` 默认保持原有效 bin 规则；可显式设置最少非零接触伙伴数。
  它是覆盖过滤，不是统计置信区间，也不会恢复缺失信息。
- 不再用常数 GC=0.5 假装完成定向。没有参考轨道、轨道恒定或相关性不足时，
  保留有效 E1 数值，标签记为 `unassigned`。
- 默认 `min_phasing_correlation=0.1` 是可调的 E1 Spearman QC 阈值，不是经过
  校准的分类准确率。GC 的适用性需结合物种和实验判断。
- 默认按特征值绝对值排序，保留 E1/E2/E3。QC 报告最佳相关分量；不会自动用
  E2 替换 E1。`sort_metric` 是显式选项。

## 输出与后续流程

原有 `eigenvector.100k.tsv` / `eigenvector.25k.tsv` 保留坐标、weight 和 E1–En。
新增 `compartment`、`phasing_status`、`assignment_reason` 列；另输出（显式传入
`sample_name` 时文件名插入样本名）：

| 文件 | 内容 |
| --- | --- |
| `eigenvalues.[sample.]RES.tsv` | 各区域特征值 |
| `compartment_qc.[sample.]RES.tsv` | 有效 bin、接触伙伴数、残差、谱间隔、各分量定向相关性；`write_qc=True` 时加逐区域棋盘/臂 QC 列 |
| `compartment_labels.[sample.]RES.tsv` | 逐 bin A-like/B-like/unassigned 及原因 |
| `compartment_parameters.[sample.]RES.json` | 参数、轨道摘要、输入 URI、区域与版本 |
| `gc_cov.RES.tsv.json` | GC 缓存来源与轨道 SHA256 |

GC 缓存校验 FASTA 路径、大小、修改时间、bin 轴摘要以及缓存文件内容摘要。
这是元数据来源校验，未对整份基因组做内容哈希；若人为保留 FASTA 大小和修改
时间而改写内容，应删除对应 GC 缓存后重算。

差异分析读取新文件时保留定向状态。未定向 bin 的 dE1 可保留为数值差异，
A/B 转换类别为 `Unassigned`；合并转换区间不跨过未定向缺口。旧四列 E1 文件
继续沿用其原有正负号解释，无法从旧文件恢复缺失的定向证据。跨样本解释仍需
使用相同区域、分辨率和处理参数，并检查分量是否对应。

O/E 计算保留末端不足一个完整 bin 的区间，`smooth=True` 实际使用
`*.avg.smoothed`。这是对原实现忽略平滑参数的修复，**重算 O/E 和 saddle 的结果
可能改变**。`smooth=False` 使用未平滑曲线。O/E 分块除法避免构造完整 expected
矩阵；返回的 O/E 和 saddle 输入仍是稠密矩阵。

Saddle 聚合按 `qrange` 筛选，排除非有限值，空分组为 NaN，严格检查矩阵与轨道
长度。A/A、B/B 统计使用经过 QC 的实际正负标签，避免把分位数上下半区误当作
A/B。绘图保留 E1 的 NaN 空缺，不修改传入数据，不再静默截短错位矩阵。

`compute_eigenvector_cooltools` 默认仍返回两个表。`process_compartment` 仍返回
DataFrame。`assign_compartments` 在未知定向时返回全 0 标签；缺失或无法定义的
强度返回 NaN。旧的自定义 `compute_compartment` 算法保留，建议 Cooler 流程使用
`process_compartment`。

## 本次验证

真实数据为 hg38 HFF chr1:0–20 Mb：从原始 1 kb 计数精确生成 25 kb、100 kb，
两者总计数均为 1,365,923，分别平衡，使用匹配的 hg38 FASTA 定向。
有效 bin 分别为 727/800、184/200。在 177 个两种尺度均完整有效的 100 kb 区间内，
25 kb E1 汇总后与 100 kb 的 Spearman 为 **0.98219**，符号一致率 **99.435%**。

8000-bin 的 25 kb 合成图上，compartment 核心（包括矩阵读取和 QC）的单线程
热运行中位耗时从 **12.540 s 降至 1.604 s**，峰值 RSS 从 **3401.6 MiB 降至
835.9 MiB**。这是该数据规模的结果，不代表整个 cfizz 工作流加速同样倍数。
小型真实区间增加校验/QC 后耗时略增。新旧 E1–E3 数值最大差约 1.71e-14。

后续验证使用了独立的 ATAC 信号、重复样本和降采样结果。请结合有效 bin 覆盖率
解读相关性和标签一致率。25 kb 网格更细，低深度数据可能无法可靠定向。
参见[验证方法](compatibility.md)和[核心实现说明](https://github.com/JC-Faulkner/cooltools/blob/main/COMPARTMENT_UPGRADE.md)。

安装后请重启已导入 cooltools/cfizz 的 Python 或 Jupyter 内核，使新实现生效。
