# 模板下载与网格构建

`stellarSpecModel.download` 是一个扁平、极度耐断网的恒星光谱模板下载与构建管线，底层由四部分组成：
1. `sources/`：统一轻量协议的 4 个公开模板源适配器；
2. `state.py`：基于 SQLite 的持久化任务队列（记录 `status`、`retries`、`error`、参数与后处理配置）；
3. `fetcher.py`：受控并发 HTTP/HTTPS & FTP 下载器（连接复用、代理、`.part` 断点续传、指数退避重试、魔数完整性校验、实时速率进度条）；
4. `pipeline.py`：参数预过滤 → 并发下载 → 可选流式裁剪/重采样与删原文件 → 单线程安全构建 HDF5 v2，同时支持导出 `aria2c` 清单。

---

## 1. 支持的数据源与物理规范（实测核验）

所有数据源在解析/构建时均**自动统一换算为表面线性通量 `erg/s/cm2/AA` 与 Å 波长**，同时在 HDF5 元数据中显式记录波长基准，防止下游引入系统误差：

| 数据源 | 协议与端点 | 可选分辨率档位（默认加粗） | 原始波长范围 | 波长基准 (`wave_frame`) | 原始通量换算 |
|---|---|---|---|---|---|
| `phoenix` | GWDG HTTPS | **`R10000`** (`10000`), `A1` (`30000`), `HiRes` (`500000`) | `R10000`: 3000–25000 Å<br/>`A1`: 3000–10000 Å<br/>`HiRes`: 500–55000 Å | **`vacuum`**（全波段真空，H$\alpha$ 在 6564.61 Å） | 原始 `erg/s/cm^2/cm` $\times 10^{-8}$ |
| `bosz2024` | MAST HLSP HTTPS | `r500`–`r20000`, **`r50000`**, `rorig` (`500000`) | 500–320000 Å | **`mixed`**（$<2000\,\text{\AA}$ 真空，$\ge 2000\,\text{\AA}$ 空气；H$\alpha$ 在 6562.82 Å） | Eddington 通量 $F = 4\pi H$ |
| `bosz2017` | MAST HLSP HTTPS | `b500`–`b20000`, **`b50000`** (`insbroad_050000`), `b300000` | 900–3000000 Å | **`vacuum`**（全波段真空，H$\alpha$ 在 6564.58 Å） | Kurucz $F = \pi \cdot \mathrm{col}_1$ |
| `allende2018` | IAC FTP (`ns/` 或 `nsc/`) | `ns/`: `ns` (`10000`), **`mns`** (`50000`)<br/>`nsc/`: `nsc` (`10000`), **`hnsc`** (`100000`), `uhnsc` (`300000`) | `ns/`: 2000–25000 Å<br/>`nsc/`: 1300–65000 Å | **`mixed`**（$<2000\,\text{\AA}$ 真空，$\ge 2000\,\text{\AA}$ 空气；H$\alpha$ 在 6562.71 Å） | Eddington 通量 $F = 4\pi H$ |

> **如何选 PHOENIX 分辨率？**
> - 处理 **LAMOST 中分（$R\approx 7500$）或低分光谱**：优先选默认 **`R10000`**（每个金属度打包成一个 `.zip`，仅 ~300–600 MB，覆盖 3000–25000 Å，下载和构建极快）；
> - 需要光学波段更高采样（0.1 Å 步长，3000–10000 Å）：选 **`A1`**；
> - 需要超高分辨（$R=500{,}000$，500–55000 Å）：选 **`HiRes`**（自动下载共享波长文件 `WAVE_PHOENIX-*.fits`）。

查看各数据源完整参数范围：

```bash
ssm sources
ssm describe phoenix
ssm describe bosz2024
ssm describe bosz2017
ssm describe allende2018
```

---

## 2. 下载目录隔离与安全规则

- 当省略 `save_dir` 时，默认保存至 `~/.stellarSpecModel/download/<source>/<resolution>/`（例如 `~/.stellarSpecModel/download/phoenix/R10000/`），不同分辨率天然隔离；
- 同一个 `save_dir` 禁止混用不同的分辨率档位，也禁止在已有预处理 `.npy` 的目录上直接更换不兼容的 `wave_range` / `resample` 配置（会主动报 `SelectionError` 防止静默污染网格）；
- 为避免误拉全库，默认必须指定至少一个参数过滤范围（如 `--teff` / `--mh`）；如确实要拉取全库，需显式传 `allow_full_grid=True` / `--allow-full`。

---

## 3. Python API 用法

### 3.1 基础下载 + 自动构建 HDF5（推荐）

```python
from stellarSpecModel.download import download_grid

summary = download_grid(
    source="phoenix",                 # "phoenix" | "bosz2024" | "bosz2017" | "allende2018"
    save_dir="./grids/phoenix_r10k",  # 可省略，默认 ~/.stellarSpecModel/download/phoenix/R10000
    teff=(4000, 8000),
    logg=(2.0, 5.0),
    mh=(-2.0, 0.5),                   # 也支持别名 feh=(-2.0, 0.5)
    alpha=(0.0, 0.0),                 # 固定 alpha=0 避免维度爆炸
    resolution="R10000",              # 或传数字如 10000 / 50000（自动选 >= 目标的最近档位）
    workers=6,
    build_hdf5=True,                  # 下载完成后单线程安全合并为 HDF5 v2
    register=True,                    # 自动注册到 ModelRegistry
)
print(summary.hdf5_path)
```

### 3.2 流式裁剪、重采样并自动删除原始大文件（省硬盘）

针对体积较大的高分模板（如 BOSZ 2024 `r50000` 或 PHOENIX `HiRes`），可在下载线程中直接流式裁剪/重采样并写出轻量 `.npy`，SQLite 标记 `done` 后立即删除原始大文件：

```python
from stellarSpecModel.download import download_grid

summary = download_grid(
    source="bosz2024",
    teff=(4500, 7500),
    logg=(2.5, 5.0),
    mh=(-2.0, 0.5),
    alpha=(0.0, 0.0),
    cm=(0.0, 0.0),
    vmicro=(2.0, 2.0),
    resolution=50000,
    wave_range=(3800, 9000),
    resample={"method": "log", "resolution": 20000},  # 等价于 {"method": "log", "step": 1/20000}
    keep_raw=False,                                   # 关键：处理完成即删原始大文件
    workers=6,
    build_hdf5="./bosz2024_opt.h5",
    register=True,
)
```

### 3.3 单独构建 / 重新裁剪已有下载目录（`build_grid`）

如果先保留了原始文件（`keep_raw=True`）或已处理好的 `.npy`，可以随时按新的波段/采样重新构建 HDF5，且无需重新下载：

```python
from stellarSpecModel.download import build_grid

h5_path = build_grid(
    "./grids/phoenix_r10k",
    output_h5=None,                                   # 省略则输出到 ~/.stellarSpecModel/grid_data/<model_id>.h5
    model_id="phoenix_R10000_opt",
    wave_range=(3800, 9000),
    resample={"method": "log", "resolution": 10000},
    register=True,
    overwrite=True,
)
```

> **单遍解压优化**：`build_grid()` 对未预裁剪的 PHOENIX MedRes `.zip` 仅扫描 ZIP 中央目录、对 Allende 2018 `.dat.bz2` 仅读 < 1 KB 的 FERRE 文件头确定参数轴，整次构建每个压缩包严格只完整解压 **1 次**。

### 3.4 Allende Prieto (2018) 细网格 vs 粗网格

```python
# 默认细网格 ns/（5D，0.25 dex [Fe/H], 0.5 dex logg；未指定时默认固定 alpha=0, vmicro=2）
download_grid(
    source="allende2018",
    grid_family="ns",
    teff=(5000, 7000),
    logg=(3.0, 5.0),
    mh=(-2.0, 0.5),
    resolution=50000,
    build_hdf5=True,
)

# 或使用 3D 粗网格 nsc/（支持 R=100,000 / 300,000）
download_grid(
    source="allende2018",
    grid_family="nsc",
    teff=(5000, 7000),
    logg=(3.0, 5.0),
    mh=(-2.0, 0.5),
    resolution=100000,
    build_hdf5=True,
)
```

---

## 4. 断点续传、代理与弱网 `aria2c` 兜底

### 随时 `Ctrl+C` 与自动续传

- 下载过程中按一次 `Ctrl+C` 会优雅停止工作线程，保留已下载的 `.part` 临时文件与 SQLite 状态；
- 重新运行**同一条命令**会自动跳过 `done` 任务、对 `.part` 发起 HTTP `Range` / FTP `REST` 续传，并重试 `failed` 任务。

### 代理配置

自动读取环境变量 `HTTP_PROXY` / `HTTPS_PROXY`，也可显式传入 `proxy="http://127.0.0.1:7890"` 或 `--proxy`。

### 弱网 `aria2c` 兜底工作流

当网络极不稳定时，可以先 `--dry-run` 生成队列，再导出 `aria2c` 清单交给 `aria2c` 多连接下载，完成后回到 `ssm` 校验并构建：

```bash
# 1. 仅发现文件并写入 SQLite 队列
ssm download bosz2024 --teff 5000:7000 --logg 3.0:5.0 --mh -1.0:0.5 --resolution 50000 --dry-run

# 2. 导出 aria2c 清单（会自动包含缺失的共享波长文件！）
ssm export-aria2 bosz2024 --resolution 50000 -o todo.aria2

# 3. 用 aria2c 断点续传下载
aria2c -i todo.aria2 -c -j 6

# 4. 回到 ssm 自动识别已落盘文件、校验并构建 HDF5
ssm download bosz2024 --teff 5000:7000 --logg 3.0:5.0 --mh -1.0:0.5 --resolution 50000
ssm build bosz2024 --resolution 50000 --register
```
