# Hi-C 和 Micro-C 预处理

[English](README.md)

这些可选脚本将双端 FASTQ 转换为平衡后的多分辨率 `.mcool`。cfizz 也可直接分析 HiC-Pro、distiller 或 4DN 等流程生成的 `.mcool` 文件。

## 用法

以下命令均在仓库根目录执行。

### 第 1 步：FASTQ 转筛选后的 pairs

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

每个样本的输入约定：

```text
/data/fastq/sampleA/sampleA_R1.fq.gz
/data/fastq/sampleA/sampleA_R2.fq.gz
```

输出文件：

```text
/out/sampleA/rawdata/sampleA/sampleA_R{1,2}.fq.gz      # fastp 清洗后
/out/sampleA/pairtools/sampleA.bam                      # bwa-mem2 比对
/out/sampleA/pairtools/sampleA.pairs.gz                 # 解析后的 pairs，含 SAM 列
/out/sampleA/pairtools/sampleA.sorted.pairs.gz          # 排序后的 pairs，含 SAM 列
/out/sampleA/pairtools/sampleA.{nodups,unmapped,dups}.pairs.gz  # 去重后的 pairs 分区
/out/sampleA/pairtools/sampleA.{nodups,unmapped,dups}.bam       # 去重后的 BAM 分区
/out/sampleA/pairtools/sampleA.nodups.UU.pairs.gz       # pairtools select（最终）
/out/sampleA/pairtools/sampleA.{stats,dedup.stats,select.stats}  # 3 个统计文件
```

### 第 2 步：pairs 转平衡后的 `.mcool`

```bash
bash src/cfizz/preprocessing/pairs2mcool.sh \
    --samples sampleA sampleB \
    --output-root /out \
    --chrom-sizes /ref/hg38.chrom.sizes \
    --base-resolution 1000 \
    --resolutions "5000,10000,25000,50000,100000,250000,500000,1000000" \
    --nproc 8
```

输入（由第 1 步生成）：

```text
/out/sampleA/pairtools/sampleA.nodups.UU.pairs.gz
```

输出：

```text
/out/sampleA/sampleA_1000.cool    # 1 kb 基础分辨率 .cool
/out/sampleA/sampleA_1000.mcool   # 多分辨率平衡 .mcool（cfizz 标准输入）
```

### 第 3 步：处理得率（可选，QC）

```bash
# 标准输出使用制表符分隔
python3 src/cfizz/preprocessing/stats.py \
    --pairtools-root /out \
    --samples sampleA sampleB \
    --display-names "WT" "KO"

# 标准输出使用易读格式，同时保存文本和 TSV 表格
python3 src/cfizz/preprocessing/stats.py \
    --pairtools-root /out \
    --samples sampleA sampleB \
    --display-names "WT" "KO" \
    --no-ppt \
    --output /out/processing_stats.txt
```

## 参数

### `fastq2pairs.sh`

| Flag | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `--samples` | ✅ | - | 空格分隔的样本 ID 列表 |
| `--data-dir` | ✅ | - | 包含 `<sample_id>/<sample_id>_R{1,2}.fq.gz` 的根目录 |
| `--output-root` | ✅ | - | 输出根目录，会创建 `<output-root>/<sample_id>/` |
| `--bwa-index` | ✅ | - | BWA-MEM2 索引前缀，如 `/ref/hg38.fa.amb` 等文件对应 `/ref/hg38.fa` |
| `--chrom-sizes` | ✅ | - | 染色体大小文件 |
| `--assembly` | | `hg38` | 装配名 |
| `--tech-type` | | `hic` | `hic` 或 `microc`，决定 pairtools select 条件 |
| `--nproc` | | `8` | CPU 线程数 |
| `--mem-sort` | | `100G` | pairtools sort 内存 |
| `--fastp-extra` | | 空 | 附加 fastp 参数，每个参数或参数值用一次 `--fastp-extra=TOKEN` |
| `--max-parallel` | | `1` | 同时处理的样本数（谨慎使用） |
| `--overwrite` / `--no-skip` | | 关闭 | 重跑所有阶段，例如修改清洗或比对选项后 |

### `pairs2mcool.sh`

| Flag | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `--samples` | ✅ | - | 空格分隔的样本 ID 列表 |
| `--output-root` | ✅ | - | 输出根目录，应与 `fastq2pairs.sh` 一致 |
| `--chrom-sizes` | ✅ | - | 染色体大小文件 |
| `--base-resolution` | | `1000` | 基础分辨率（1 kb） |
| `--resolutions` | | `5000,10000,25000,50000,100000,250000,500000,1000000` | 逗号分隔的多分辨率层级 |
| `--nproc` | | `8` | balance 线程数 |
| `--max-parallel` | | `1` | 同时处理的样本数 |
| `--overwrite` / `--no-skip` | | 关闭 | 重建两个矩阵文件 |

### `stats.py`

| Flag | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `--pairtools-root` | ✅ | - | 包含 `<sample_id>/pairtools/` 的根目录 |
| `--samples` | ✅ | - | 样本 ID 列表（空格分隔） |
| `--display-names` | | 与 samples 同 | 与 `--samples` 一一对应的显示名 |
| `--output` | | 无文件 | 保存含汇总的易读 `.txt` 和同名的 `.tsv` |
| `--ppt` / `--no-ppt` | | `--ppt` | 选择制表符分隔的标准输出或含汇总的易读表格 |

## 行为细节

### `fastq2pairs.sh` 内部流水线

```text
6 步：
  1. fastp             QC + adapter 修剪
  2. bwa-mem2 + samtools view   FASTQ → BAM
  3. pairtools parse   BAM → 含 SAM 列的 pairs.gz
  4. pairtools sort    按 (chrom1, chrom2, pos1, pos2) 排序
  5. pairtools dedup 和 split   去重并输出 nodups / unmapped / dups 的 pairs 和 BAM 文件
  6. pairtools select  按 hic/microc 条件过滤 + pairtools stats
```

`fastp.json` 和 `fastp.html` 默认位于各样本的清洗目录。自定义报告路径时每次只处理一个样本。解析时保留 SAM 序列和质量值，按染色体和坐标统一两端顺序后再去重。

| 技术 | 每端 MAPQ | 同染色体间距 | 每端读长 |
|---|---|---|---|
| Hi-C | ≥ 10 | > 2,000 bp | 不限 |
| Micro-C | ≥ 20 | > 500 bp | 50–600 bp（含端点） |

跨染色体接触不设间距阈值。缺少必需列、旧版未排序两端、切换技术或装配名都会触发重新解析。更换参考索引或质控参数后，请加 `--overwrite` 从头重跑。并行样本中有一项失败，脚本即返回非零状态。

### `pairs2mcool.sh` 内部流水线

`cooler cload pairs` 生成基础分辨率的 `.cool`。`cooler zoomify` 生成多分辨率矩阵，`cooler balance` 对每个分辨率进行平衡。

筛选后的 pairs 或染色体大小文件更新时，会重建两个矩阵文件。基础 `.cool` 文件更新时，会重建对应的 `.mcool`。指定数值分辨率列表时，如果最新的 `.mcool` 恰好包含所请求的层级和基础分辨率，且各层的权重已收敛并含有效值，就会复用。使用 `B` 等 cooler 级数语法时，会重新运行 `zoomify`。任一层未收敛或无可用权重时，保留原矩阵并报错。

### `stats.py` 3 步得率表

| 步骤 | 解析的 stats 文件 | 输入 pairs | 输出 pairs | 描述 |
|---|---|---|---|---|
| 1. `pairtools parse` | `<sample_id>.dedup.stats`（`total_mapped`） | 总 pairs | 两侧都比对成功的 pairs | mapping 率 + 单侧 + 未比对占比 |
| 2. `pairtools dedup` | `<sample_id>.dedup.stats` | total_mapped | total_nodups | dups 率 |
| 3. `pairtools select` | `<sample_id>.select.stats` | total_nodups | final | 最终保留率 + 累计得率 |

汇总区按样本打印：原始总 pairs / 最终高质量 pairs / 总体得率。

## 依赖

| 工具 | 渠道 | 用途 |
|---|---|---|
| fastp | bioconda | 读段质控和修剪 |
| bwa-mem2 | bioconda | 比对 |
| samtools | bioconda | BAM 转换和验证 |
| pairtools | 本地构建 1.2.0 | pairs 处理 |
| cooler 0.12.1 | bioconda | 矩阵生成和平衡 |
| Python ≥ 3.9 | - | 第 3 步的 `stats.py` |

创建环境后，安装本地构建的 pairtools。[安装指南](../../../README.zh-CN.md#安装)

## 注意事项

内存有限时，将 `--max-parallel` 保持为 1。每个样本的比对和 pairs 排序都可能占用大量内存。
