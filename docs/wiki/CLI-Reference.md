# 命令行工具 `ssm` 完整参考

安装包后即可在终端直接使用 `ssm`（`stellarSpecModel.cli:main`）。所有支持区间筛选的参数均兼容**负数开头区间**（例如 `--mh -2.0:0.5`，无需再写 `--mh=-2.0:0.5`）。

---

## 命令总览

| 子命令 | 作用 |
|---|---|
| `ssm sources`（别名 `archives`） | 列出支持的公开光谱模板源 |
| `ssm describe <source>` | 查看数据源的详细物理元数据、分辨率档位与参数范围 |
| `ssm download <source> [save_dir]` | 参数预过滤、并发断点续传下载（可选流式裁剪与构建 HDF5） |
| `ssm status <save_dir\|source>` | 查看 SQLite 下载队列进度与近期失败原因 |
| `ssm export-aria2 <save_dir\|source>` | 将未完成任务及缺失共享波长文件导出为 `aria2c -i` 清单 |
| `ssm build <save_dir\|source>` | 将下载目录单线程安全合并为 HDF5 v2 网格 |
| `ssm register [path]` | 注册单个 `.h5` 文件、整个目录，或 `--scan` 扫描默认目录 |
| `ssm remove <model_id>` | 从注册表移除模型记录（可选 `--delete-file` 同时删除 `.h5` 文件） |
| `ssm list` | 列出注册表中所有模型及其物理文件状态（严格只读） |
| `ssm info <model_id>` | 查看已注册模型的完整元数据、网格形状与波长点数 |
| `ssm completion <bash\|zsh>` | 输出 Bash / Zsh Tab 键补全脚本 |

---

## 1. `ssm sources` / `ssm describe`

```bash
ssm sources
ssm sources --json

ssm describe phoenix
ssm describe bosz2024
ssm describe bosz2017
ssm describe allende2018 --json
```

---

## 2. `ssm download`

```bash
ssm download <source> [save_dir] [OPTIONS]
```

**常用选项**：
- `save_dir`：可选，省略时默认保存到 `~/.stellarSpecModel/download/<source>/<resolution>/`；
- 参数范围（`MIN:MAX` 格式）：`--teff`、`--logg`、`--mh`（别名 `--feh` / `--metallicity`）、`--alpha`、`--cm`（别名 `--carbon`）、`--vmicro`；
- `-R, --resolution`：分辨率档位名或数值（如 `R10000`、`A1`、`HiRes`、`50000`、`r50000`）；
- `--grid-family {ns,nsc}`：仅用于 `allende2018`（默认 `ns` 细网格）；
- `--wave-range MIN:MAX`、`--resample SPEC`：流式裁剪与重采样（`SPEC` 如 `log:1e-4`、`linear:1.0`、`R:15000`）；
- `--keep-raw` / `--no-keep-raw`：是否在流式处理完成后保留原始大文件（默认 `--keep-raw`）；
- `--build-h5 PATH` / `--register`：下载完成后自动构建 HDF5 / 注册进注册表；
- `--workers N`（默认 6）、`--proxy URL`、`--retries N`（默认 5）、`--refresh`（强制刷新远端索引缓存）、`--allow-full`、`--dry-run`、`--json`。

**典型示例**：

```bash
# 预演 PHOENIX R10000
ssm download phoenix --teff 4500:7500 --logg 3.0:5.0 --mh -2.0:0.5 -R R10000 --dry-run

# 下载 BOSZ 2024 R=50000 并流式裁剪至 3800-9000 A、R=15000 后自动清理原始大文件
ssm download bosz2024 --teff 4500:7500 --logg 2.5:5.0 --mh -2.0:0.5 \
    --alpha 0:0 --cm 0:0 --vmicro 2:2 -R 50000 \
    --wave-range 3800:9000 --resample R:15000 --no-keep-raw --workers 6
```

---

## 3. `ssm status` / `ssm export-aria2`

`save_dir` 参数既可以传**目录路径**，也可以直接传**数据源名**（配合 `-R` 自动定位默认下载目录）：

```bash
# 查看下载进度与最近 10 条失败记录
ssm status phoenix -R R10000
ssm status ./my_downloads --show-failed 20 --json

# 导出 aria2c 续传清单（自动包含缺失的共享波长文件）
ssm export-aria2 bosz2024 -R 50000 -o todo.aria2 --proxy http://127.0.0.1:7890
aria2c -i todo.aria2 -c -j 4
```

---

## 4. `ssm build`

```bash
ssm build <save_dir|source> [OPTIONS]
```

**常用选项**：
- `-R, --resolution`：传数据源名时指定对应分辨率子目录；
- `-o, --output PATH`：输出 `.h5` 路径（省略时默认输出至 `~/.stellarSpecModel/grid_data/<model_id>.h5`）；
- `--model-id ID`：自定义网格 ID（默认 `<source>_<resolution>`）；
- `--wave-range MIN:MAX`、`--resample SPEC`：构建时裁剪/重采样（对原始文件和已预处理 `.npy` 均生效）；
- `--dtype TYPE`：`flux_tensor` 存储精度（如 `float32`、`float64`、`float16`，默认 `float32`）；
- `--workers N`：原始文件多进程并行解压/解析进程数（默认大网格自动取 `min(8, CPU 核数)`，主进程单写盘）；
- `--compression {gzip,lzf,none}`、`--compression-level 0-9`：HDF5 压缩算法与 `gzip` 压缩级别（默认 `gzip` 级别 4；追求极致构建速度可设 `--compression-level 1` 或 `--compression lzf`）；
- `--register`：构建完成后自动注册到 `ModelRegistry`；
- `--overwrite`：覆盖已有输出文件。

**示例**：

```bash
# 默认输出到 ~/.stellarSpecModel/grid_data/phoenix_R10000.h5 并自动注册
ssm build phoenix -R R10000 --register

# 多进程加速构建大规模 BOSZ 2017 目录（可选更快的压缩档位）
ssm build bosz2017 --workers 8 --compression-level 1 --register --overwrite
ssm build bosz2017 --workers 8 --compression lzf --register --overwrite

# 自定义裁剪波段、重采样和输出路径
ssm build phoenix -R R10000 -o ./phoenix_opt.h5 \
    --wave-range 3800:9000 --resample R:10000 --model-id phoenix_opt --register --overwrite
```

---

## 5. `ssm register` / `ssm list` / `ssm info`

```bash
# 扫描默认 grid_data/ 与 cache/ 目录，自动注册所有合法 SpecGrid HDF5
ssm register --scan

# 原地注册单个文件（可选自定义 ID）
ssm register /data/grids/phoenix_R10000.h5
ssm register /data/grids/phoenix_R10000.h5 --model-id my_phoenix --overwrite

# 复制到默认 grid_data/ 目录并注册
ssm register /tmp/phoenix_R10000.h5 --copy

# 扫描并注册外部整个目录
ssm register /data/share/grids/

# 查看已注册列表与详情
ssm list
ssm list --kind archive
ssm info phoenix_R10000
ssm info phoenix_R10000 --full-axes   # 打印每个参数轴的完整节点列表
ssm info phoenix_R10000 --json

# 从注册表移除记录（默认保留硬盘上的 .h5 文件）
ssm remove phoenix_R10000
# 同时删除对应的 .h5 文件
ssm remove phoenix_R10000 --delete-file
```

---

## 6. `ssm completion`

```bash
eval "$(ssm completion bash)"   # Bash
eval "$(ssm completion zsh)"    # Zsh
```
