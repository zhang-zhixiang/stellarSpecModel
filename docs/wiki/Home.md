# `stellarSpecModel` Wiki

欢迎使用 **`stellarSpecModel`** —— 一个面向恒星光谱分析与 MCMC 拟合的 Python 科学工具包，提供从**公开恒星大气模型库断点续传下载 → 流式裁剪/重采样 → HDF5 v2 网格构建 → 跨机注册管理 → N 维插值与子网格派生 → 单/双星 SED 合成**的完整工作流。

---

## 核心特性

- **极简、耐断网的模板下载管线（`stellarSpecModel.download` / `ssm` CLI）**
  - 支持 **PHOENIX-ACES**（默认中分 `R10000`、`A1` 及高分 `HiRes`）、**BOSZ 2024**、**BOSZ 2017**、**Allende Prieto et al. (2018)**（细网格 `ns/` 与粗网格 `nsc/`）；
  - SQLite 持久化队列 + `.part` Range/REST 断点续传 + `Ctrl+C` 安全中断 + 弱网 `aria2c` 清单导出；
  - 支持流式波长裁剪与精确像素重叠通量守恒重采样，自动清理原始大文件（`keep_raw=False`）。
- **物理自洽的 HDF5 v2 网格格式（`SpecGrid`）**
  - 全源统一换算为**表面线性通量 `erg/s/cm2/AA`** 与 **Å（Angstrom）波长**；
  - 显式保存 `flux_units`、`wavelength_units`、`wave_frame`（`vacuum` / `air` / `mixed`）、`wave_air_threshold_aa`（`2000.0`）、`fixed_parameters`、`grid_hash` 等元数据；
  - 内置标准 Ciddor (1996) / IAU 真空↔空气波长转换（`model.wave_vacuum`）。
- **高性能插值与面向 MCMC 的子网格派生（`SpecModel`）**
  - `get_flux()` 精确命中网格节点时自动降维切片，避免邻近物理空洞（`NaN`）污染；
  - `derive()` 支持按参数范围/离散点筛选（单点轴自动降维并写入 `fixed_parameters`）、按步长或分辨率（`resolution`）重采样，带哈希磁盘缓存；
  - 默认 `derive(..., lazy=False)` 返回全内存网格，天然适配 Linux `fork` Copy-on-Write 物理内存共享，并对跨 `fork` 误用 `lazy=True` 提供快速报错保护。
- **跨服务器迁移友好（`ModelRegistry` & `ssm register`）**
  - 在一台服务器上构建好 `.h5` 文件后，直接复制到另一台机器并执行 `ssm register` / `ssm register --scan` 即可立即使用，完整保留全部科学元数据。
- **单星 / 双星 SED 与测光模块**
  - `SEDModel`、`ObservedSEDModel`、`BinarySEDModel` 和 `phot_util` 均兼容新版 `SpecModel` 与历史网格类（`MARCS_Model`、`BTCond_Model`、`TlustyModel`、`TlustyWDModel`）。

---

## 整体工作流架构

```mermaid
flowchart LR
    A["公开模板库<br/>PHOENIX / BOSZ / Allende2018"] -->|"ssm download / download_grid"| B["SQLite 任务队列<br/>+ 断点续传下载"]
    B -->|"可选流式裁剪/重采样"| C["轻量中间文件 .npy<br/>或原始文件 raw/"]
    C -->|"ssm build / build_grid"| D["HDF5 v2 网格<br/>(phoenix_R10000.h5)"]
    D -->|"复制到其他服务器<br/>ssm register"| E["ModelRegistry<br/>(user_registry.json)"]
    E -->|"SpecModel.get()"| F["SpecModel<br/>get_flux() / wave_vacuum"]
    F -->|"derive(select, wavelength)"| G["内存子网格<br/>并行 MCMC / SED 拟合"]
```

---

## 5 分钟快速上手

### 场景 A：已有从其他服务器复制来的网格文件（例如 `phoenix_R10000.h5`）

```bash
# 1. 将文件放入默认网格目录 ~/.stellarSpecModel/grid_data/，一键扫描注册
cp phoenix_R10000.h5 ~/.stellarSpecModel/grid_data/
ssm register --scan

# 或者直接原地注册任意路径下的 .h5 文件（不移动文件）：
# ssm register /data/grids/phoenix_R10000.h5

# 2. 查看已注册模型与元数据
ssm list
ssm info phoenix_R10000
```

在 Python 中加载、派生并插值：

```python
from stellarSpecModel import SpecModel

# 加载主网格，派生出目标波段和参数范围的内存子网格（推荐用于 MCMC）
with SpecModel.get("phoenix_R10000", lazy=True) as base:
    model = base.derive(
        select={"teff": (4500, 7000), "logg": (3.0, 5.0), "feh": (-1.5, 0.5)},
        wavelength={
            "range": (4800, 6800),
            "resample": {"method": "log", "resolution": 15000},
        },
    )

print(model.flux_units, model.wavelength_units, model.wave_frame)
flux = model.get_flux(teff=5777, logg=4.44, feh=0.0)
wave_vac = model.wave_vacuum
```

### 场景 B：从零下载公开模板并构建 HDF5 网格

```bash
# 1. 查看支持的数据源与分辨率档位
ssm sources
ssm describe phoenix

# 2. 预演（dry-run）检查匹配文件数与体积，不下载光谱
ssm download phoenix --teff 4500:7500 --logg 3.0:5.0 --mh -2.0:0.5 --resolution R10000 --dry-run

# 3. 执行下载（默认保存到 ~/.stellarSpecModel/download/phoenix/R10000，支持 Ctrl+C 续传）
ssm download phoenix --teff 4500:7500 --logg 3.0:5.0 --mh -2.0:0.5 --resolution R10000 --workers 6

# 4. 构建 HDF5 v2 网格并自动注册到 ModelRegistry
ssm build phoenix --resolution R10000 --register
```

---

## 文档目录

| 页面 | 内容简介 |
|---|---|
| [安装、配置与命令补全](Installation-and-Configuration.md) | 依赖安装、环境变量、目录结构、Bash/Zsh Tab 补全配置 |
| [模板下载与网格构建](Downloading-and-Building-Grids.md) | 四大数据源参数与物理单位、流式裁剪重采样、代理与 `aria2c` 兜底 |
| [跨机迁移与网格注册](Grid-Management-and-Migration.md) | 多台服务器共享 `.h5` 网格、`ssm register`、HDF5 v2 结构与只读 `$HOME` |
| [SpecModel 插值、派生与波长转换](SpecModel-and-Derivation.md) | `get_flux` 空洞处理、`derive` 全部用法、通量守恒重采样与真空/空气波长转换 |
| [并行 MCMC 拟合最佳实践](Parallel-MCMC-Best-Practices.md) | `emcee` + Linux `fork` 物理内存共享、防踩坑指南与完整脚本模板 |
| [单星 / 双星 SED 与测光模块](SED-and-Photometry.md) | `SEDModel`、`ObservedSEDModel`、`BinarySEDModel`、`phot_util` 及历史网格兼容 |
| [命令行工具 `ssm` 完整参考](CLI-Reference.md) | 所有子命令、参数格式与 JSON 输出说明 |
