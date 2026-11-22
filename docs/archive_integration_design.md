# stellarSpecModel 光谱数据库自动接入 —— 技术分析与设计文档

> 版本：v0.2（设计 + 首批实现）
> 日期：2026-11-20
> 范围：架构分析、方案设计，以及 BOSZ / PHOENIX / BT-Settl / APOGEE 四个适配器的首批实现。
> v0.1 的纯设计阶段未修改任何现有代码；v0.2 的实现改动见 §0.1。
> 结论先行：现有 `SpecGrid`/`SpecModel` 的"任意维参数轴 + log10 通量张量 + HDF5"模型足以承载全部候选数据库；本方案不新增第二套插值实现，只在**下载层**和**预处理层**做扩展，并对 HDF5 格式做向后兼容的 v2 增量。

---

## 0.1 实现进度（v0.2）

已实现（代码位于 `stellarSpecModel/archive/` 与 `stellarSpecModel/preprocess/`）：

| 组件 | 状态 |
|---|---|
| HDF5 v2（语义属性、`grid_parameters` 持久化、压缩、原子写） | ✅ |
| `derive` 无波长操作崩溃 / 缓存键受父网格影响 | ✅ 已修 |
| 懒加载 `__init__`（核心 import 不再拉起 pyphot/spectool） | ✅ |
| 下载层（缓存、断点续传、重试、校验、离线、并发） | ✅ |
| 预处理（通量守恒重采样、洞、单值轴转固定参数、0 通量处理） | ✅ |
| BOSZ 2024（bulk 脚本发现、R500…rorig、4πH） | ✅ 端到端实测 |
| PHOENIX Göttingen（共享波长、HiRes、默认 dln=1e-4） | ✅ 端到端实测 |
| BT-Settl SVO（SSAP→fid、cifist、ASCII 解析） | ✅ 端到端实测 |
| APOGEE DR17（composition 文件、4D FITS 立方、范围过滤） | ✅ 适配器 + 合成 FITS 单测；未实测 0.65 GB 下载 |
| CLI（archives/describe/plan/fetch/build/list/info/citations） | ✅ |
| POLLUX | ⏸ 暂缓（robots 禁止自动抓取、VO 503） |

实现中的三处设计细化：

1. **单值轴降级为固定参数**：若某次选择在某根轴上只有一个取值（如 `metallicity=(0,0)`），该轴不进入插值（避免"单点轴"），其值写入 `fixed_parameters`，从而得到 `(teff, logg)` 二维网格。
2. **`SpecGrid` 实现移到 `grid.py`**，`SpecGrid.py` 仅作兼容导入层；这样 `from stellarSpecModel import SpecGrid` 能稳定拿到类，而不会被子模块同名属性覆盖。
3. **"固定到某一日期快照"** 通过 pinned manifest 实现：首次发现后缓存文件清单 + `manifest_hash` + 逐文件 size/sha256，后续构建复用该清单；`--refresh` 才重新发现。

---

## 0. 摘要与核心结论

1. **现有架构比预想的更适合扩展。** `SpecGrid` 已经支持任意维参数轴、`valid_mask`、逐节点 `grid_parameters` 和 lazy 加载；`SpecModel.get_flux` 的"定位局部 2×2×…包围盒 + `RegularGridInterpolator` 线性插值"与参数轴个数无关。新数据库只需要被转换成同一个张量结构，插值代码一行都不用改。
2. **真正缺的是"语义"和"获取"，不是"插值"。** 当前 HDF5 没有显式记录 `flux_scale`（实际约定是 log10）、`flux_units`、`flux_kind`（面通量/观测通量）、波长介质（air/vacuum）、来源与版本；`to_hdf5` 还会静默丢失 `grid_parameters`。这些是接入外部数据库前必须补齐的。
3. **BOSZ 2024 是唯一可以"今天就做成端到端"的库**：官方 HTTPS 静态目录、可枚举、按分辨率共享一份波长网格、单文件 R=500 仅 44 KB、CC BY 4.0、覆盖 2800–16000 K。用户示例中的选择范围在 R=500 下约 **1603 个谱、约 71 MB 原始数据**，完全在可接受范围内。
4. **PHOENIX 的前提需要修正**：SVO 并不托管 Husser et al. (2013) 的 `PHOENIX-ACES-AGSS-COND-2011` 网格；该网格的官方数据在 Göttingen/GWDG 的静态 FTP-over-HTTPS 目录（27,704 个文件、162.2 GiB），SVO 上只有 Allard 系列的 BT-Settl/BT-NextGen 等。
5. **POLLUX 目前不应做自动抓取**：现行站点 `pollux.oreme.org` 的 `robots.txt` 明确禁止 `curl`/`wget`/`python-requests` 等客户端，VO SSAP/TAP 处于 503，且没有公开 API。建议本阶段只做"手工导出 + 导入"适配或直接推迟。
6. **推荐实施顺序**：BOSZ 2024 → PHOENIX (Göttingen) → BT-Settl (SVO, 子集) → APOGEE MARCS (子集) → POLLUX (暂缓)。

---

## 1. 当前项目架构分析

### 1.1 代码地图（实测，`main` @ 5855785）

| 文件 | 行数 | 角色 | 状态 |
|---|---:|---|---|
| `stellarSpecModel/SpecGrid.py` | 137 | **新**数据容器：任意维轴 + 通量张量 + HDF5 I/O | 可复用，需小幅扩展 |
| `stellarSpecModel/specmodel.py` | 613 | **新**模型层：`load/get/derive/get_flux`、缓存、registry 集成 | 可复用，需修 bug |
| `stellarSpecModel/registry.py` | 391 | 模型注册表（JSON，单例） | 可复用，需扩展 kind |
| `stellarSpecModel/config.py` | 125 | 路径、`grid_names`、selenium 下载 | 仅保留路径部分；下载层被新模块替代 |
| `stellarSpecModel/stellarSpecModel.py` | 348 | **旧**`StellarSpecModel` 及 MARCS/BTCond 子类 | 冻结，保持兼容 |
| `stellarSpecModel/tlusty.py` / `tlustyWD.py` | 67 / 34 | 旧 TLUSTY 网格（按 logg 分段 / 2D WD） | 冻结 |
| `stellarSpecModel/SED_model.py` / `binary_SED_model.py` | 367 / 300 | SED 合成、测光、消光 | 冻结（但有 import 期副作用，见 1.9） |
| `stellarSpecModel/phot_util.py` | 164 | 滤光片/星等转换 | 冻结 |
| `stellarSpecModel/default_registry.json` | 41 | 默认注册表（**含占位 URL/假校验和**） | 需清理 |
| `test/*.py` | 9 个脚本 | 手工运行 + `plt.show()` | 需保留；新增 `tests/` |
| `demo.py`, `README.md` | — | 示例 | 需更新 |

### 1.2 SpecGrid：数据结构与接口

```python
SpecGrid(wave, axes, axis_names, flux_tensor,
         valid_mask=None, grid_parameters=None, metadata=None, h5_file=None)
```

- `wave`：1D 波长数组（float64）。
- `axes: dict[str, np.ndarray]`：每根参数轴的取值，**必须升序**（`get_flux` 依赖 `searchsorted`）。
- `axis_names: tuple[str]`：维度顺序，决定 `flux_tensor` 的前 N 维。
- `flux_tensor`：形状 `axes... + (n_wave,)`。**约定为 log10(flux)**，但代码和文档都没有显式声明——这是本次接入必须显式化的第一个语义。
- `valid_mask`：形状 `axes...` 的 bool，True 表示该参数节点有效。
- `grid_parameters`：形状 `axes...` 的逐节点附加量（如 `vturb`、`alpha`、`filename`）。**`get_flux` 不使用它**，仅作元信息。
- `metadata`：写入 HDF5 根属性（只能存标量/字符串/数组，不能存 dict）。
- 校验：`_validate_dimensions()` 检查 mask 与 flux 形状。
- HDF5：
  - `from_hdf5(filepath, lazy=True)`：`lazy=True` 时保留 h5py 文件句柄，`flux_tensor` 不读入内存；`close()`/`with` 负责关闭。
  - `to_hdf5(filepath)`：写 `wave`、`flux_tensor`、`valid_mask`、`axes/<name>`、属性 `axis_names` + metadata。
  - 属性：`shape`、`ndim`、`n_wave`。

**实测：现有新格式网格**（`~/.stellarSpecModel/grid_data/marcs_base_grid.h5`，1.4 GB）：

```
axes/{teff,logg,feh}          float64/int64
flux_tensor                   (32,13,15,100724) float32
valid_mask                    (32,13,15) bool       # True 74.7%
grid_parameters/{C,N,O,alpha,feh,filename,geometry,logg,mass,teff,vturb}
wave                          (100724,) float64      # 1300–200007 Å，log 采样
根属性: axis_names, creation_date, format_version=1, id, is_derived,
        storage=dense, wave_sampling=log, reference, URL
```

`get_flux(teff=5700, logg=4.5, feh=0.0)` 实测返回线性通量（内部 `10**log10`），耗时约 37 ms（含首次磁盘读取）。

### 1.3 SpecModel：实现与插值算法

- `SpecModel(grid)`：只持有 `SpecGrid`。
- `SpecModel.load(path, lazy=True)`：`SpecGrid.from_hdf5` 的薄封装。
- `SpecModel.get(model_id, lazy=True)`：registry → 校验 status → `get_absolute_path`（自动穿透 alias）→ `load`。
- `list_models(kind=None)`：打印表格；**每次调用都会 `refresh_status()` 并 `save()` 写盘**。
- `derive(select=None, wavelength=None, alias=None, cache_dir=None, overwrite=False, progress=False)`：
  1. 用 `select` 对参数轴做**子集裁剪**（不做参数方向插值）；
  2. 用 `wavelength={"range": (...)}` 裁剪波长；`{"method": "linear"|"log", "step": ...}` 或 `{"grid": ndarray}` 重采样；
  3. 重采样时 `10**log_flux → pyrebin.rebin_padvalue → log10`，即**先回到线性通量再重采样**（正确的通量守恒做法），最后再转回 log10；
  4. 计算 md5 缓存键 → 写 `cache_PATH/<parent>_derived_<hash>.h5` → 注册 `derived`/`alias`。
- `get_flux(**kwargs)`：
  - 要求**所有** `axis_names` 都传入；
  - 逐轴 `searchsorted` 定位相邻两点（`idx_left = clip(..., 0, len-2)`），组成 2×2×…×(n_wave) 局部张量；
  - `RegularGridInterpolator(..., method='linear', bounds_error=True)`；
  - 若插值结果含 NaN → 抛"physical hole"；返回 `10**result`。

**对网格结构的要求（关键）**：

| 要求 | 影响 |
|---|---|
| 每根轴至少 2 个点 | 单点轴只是"碰巧能跑"（`clip(...,0,-1)` 的副作用），不应依赖 |
| 轴严格升序、无重复 | `searchsorted` 与 `RegularGridInterpolator` 的前提 |
| 张量必须是**完整笛卡尔积** | 不规则网格必须用"轴并集 + NaN 洞"表示 |
| 洞用 NaN 编码 | `get_flux` 只看 NaN，不看 `valid_mask` |
| 通量为 log10 | 线性插值发生在 log 空间 |

**实测**：在网格节点上 `get_flux` 与存储值完全一致（相对误差 0.0），可作为回归测试断言。

### 1.4 当前支持的光谱网格类型

| 类 | 底层 HDF5 | 轴 | 覆盖 | 分辨率 | 获取方式 |
|---|---|---|---|---|---|
| `MARCS_Model` | `MARCS_grid.hdf5`（legacy） | teff, feh, logg | 2700–8000 K, −4..1, 2..5 | 低 | 坚果云 + selenium |
| `MARCS_Model_hiRes` | `MARCS_grid_hiRes.hdf5` | 同上 | 同上 | 高（4 km/s） | 同上 |
| `BTCond_Model` | `BTCond_grid.hdf5` | teff, feh, logg | 3500–8000 K, −4..0.5, 1..5 | 低 | 同上 |
| `BTCond_Model_hiRes` | `BTCond_grid_hiRes.hdf5` | 同上 | 同上 | 高 | 同上 |
| `BTCond_Model_R7500/R1800/R500/R100` | 各自 hdf5 | 同上 | 同上 | R=7500/1800/500/100 | 同上 |
| `TlustyModel` | `tlusty_grid.hdf5` | 按 logg 分段的多套 (teff, z, logg) | 由文件决定 | 高 | 手动 |
| `TlustyWDModel` | `TlustyGrids.hdf5` | teff, logg | 白矮星 | 高 | 手动 |
| **新格式 base grid** | `marcs_base_grid.h5` / `marcsTurb_base_grid.h5` | teff, logg, feh | 2500–8000 K | log 采样，60 万点 | 手动/脚本生成 |

两代实现并存：

- **旧栈**：`StellarSpecModel` 子类 → 固定 3 轴 → `RegularGridInterpolator`（构造时一次性建好）；HDF5 是 `default/{wave,teff,feh,logg,spec_grid}`；下载靠 `config.fetch_grid` + selenium 点网页。
- **新栈**：`SpecGrid` + `SpecModel` → 任意轴、lazy、derive、registry；HDF5 是根级布局。

本次扩展**只面向新栈**，旧栈冻结。

### 1.5 HDF5 组织方式（实测两种布局）

**旧布局**（`MARCS_grid.hdf5`、`BTCond_grid.hdf5`、`TLUSTY`）：

```
/default/wave        (10000,) float64
/default/teff        (30,) int64
/default/feh         (14,) float64
/default/logg        (7,)  float64
/default/spec_grid   (30,14,7,10000) float64   # log10 flux
```

**新布局**（`marcs_base_grid.h5`、derive 产物）：见 1.2。

结论：新布局已经是"自描述"的雏形（`format_version`、`storage`、`wave_sampling`、`reference`），但缺少 5.1 节列出的关键语义字段。

### 1.6 光谱加载、缓存与预处理

- 路径（`config.py`，均可用环境变量覆盖）：
  - `cache_PATH = $stellarSpecModel_cache_PATH` 或 `~/.stellarSpecModel/cache/`（derive 产物）
  - `grid_PATH = $stellarSpecModel_grid_PATH` 或 `~/.stellarSpecModel/grid_data/`（基础网格）
  - `user_registry.json`：`~/.stellarSpecModel/user_registry.json`（运行时状态）
  - `default_registry.json`：包内静态默认表
- 缓存键：`md5(json(selection, wavelength))`，**不包含父网格内容哈希/版本**，父网格更新后会错误命中旧 derive 结果。
- 缓存文件：`<parent_id>_derived_<hash>.h5`，无压缩。
- `derive` 的内存行为：`cropped_flux = self.grid.flux_tensor[np.ix_(*local_indices)]` 会把整个包围盒读入内存。对 1.4 GB 网格做全 Teff 选择时是 GB 级分配。
- 旧下载：`config.fetch_grid` → selenium 打开坚果云分享页 → 点"下载" → 轮询 60 s → `md5` 校验。无断点续传、无重试、无版本、依赖 GUI 浏览器。

### 1.7 测试体系

| 文件 | 覆盖内容 | 问题 |
|---|---|---|
| `test/test_MARCS.py` | MARCS 网格打印 + 高斯平滑 + 画图 | 需要 235 MB 网格 + 联网下载 + GUI |
| `test/test_btcond.py` | 6 个 BTCond 分辨率对比 | 同上，最重的 hiRes 1.6 GB |
| `test/test_compare_BTCond_hiRes_MARCS.py` | 采样间隔对比 | 同上 |
| `test/test_SED_model.py` | SED 合成/观测拟合 | `plt.show()`，依赖 `mags.dat` 相对路径 |
| `test/test_binary_SED_model.py` | 双星 SED/chi2 | `plt.show()`，依赖 `SEDinfo.csv` 相对路径 |
| `test/test_tlusty.py`, `test_tlustyWD.py` | TLUSTY 网格 | 需要手工放置的大文件 |
| `test/test_w3_filter.py` | 滤光片对比 | 相对路径 `../stellarSpecModel/...` |

结论：没有 `pytest` fixture/marker/CI；所有测试默认联网 + 交互式绘图；不能作为回归基线。新增测试必须**默认离线**。

### 1.8 可直接复用 vs 需要扩展

| 组件 | 结论 | 理由 |
|---|---|---|
| `SpecGrid` 容器/校验/HDF5 读写 | **复用 + 扩展** | 任意维 + mask + grid_parameters 已够用；需补 v2 属性、`grid_parameters` 持久化、压缩 |
| `SpecModel.get_flux` 插值 | **原样复用** | 与轴数无关；不得重写 |
| `SpecModel.derive` 裁剪/重采样 | **复用 + 修 bug** | 重采样逻辑正确；`wave=None` 路径会崩 |
| `registry` | **复用 + 扩展** | 需新增 `archive` kind、父哈希、来源 manifest |
| `config` 路径管理 | **复用 + 扩展** | 新增 `archive_PATH`、`grids_PATH`；旧 `grid_names` 保留但不再用于新流程 |
| `config.fetch_grid`/selenium | **不复用** | 不可测试、不可续传、依赖网页 |
| `StellarSpecModel` 旧栈 | **冻结** | 保证 `MARCS_Model()` 等公开 API 不变 |
| `SED_model`/`binary_SED_model` | **冻结** | 但它们 import 期副作用需单独处理（1.9） |

### 1.9 实测发现的问题清单（按优先级）

| # | 问题 | 证据 | 影响 | 建议处理阶段 |
|---|---|---|---|---|
| P1 | `SpecGrid.to_hdf5` **不写 `grid_parameters`** | 写入后重新打开，`grid_parameters == {}` | 任何"原始元信息保存"需求都会丢数据 | Stage 0 |
| P2 | `derive(select=...)` 不带波长操作时崩溃 | `new_wave=None` 传给 `SpecGrid` → `len() of unsized object` | 仅按参数裁剪这一最常用路径不可用 | Stage 0 |
| P3 | `derive` 文档写 `wavelength={"resample": {...}}`，实现读的是顶层 `method`/`step` | 代码 150–153 行 | 文档示例静默不生效 | Stage 0（改文档或兼容两种写法） |
| P4 | `get_flux` **完全不看 `valid_mask`**，只看 NaN | 代码 600–603 行 | 预处理必须把无效节点写成 NaN，否则插值会"穿过"无效区 | 设计约束 + 测试 |
| P5 | 通量尺度/单位/波长介质**未持久化** | v1 属性里没有 `flux_scale`/`flux_units` | 无法区分 log10 vs 线性、Fλ vs Fν、面通量 vs 观测通量 | Stage 0（v2） |
| P6 | `SEDModel`/`BinarySEDModel` 的默认参数 `specmodel=BTCond_Model()` 在 **import 时**求值 | `SED_model.py:20` | `import stellarSpecModel` 就可能触发下载/selenium | Stage 0（改为 `None` + 懒加载） |
| P7 | `registry.scan` 只匹配 `*.h5`，漏 `*.hdf5` | `rglob("*.h5")` | 旧网格不会被自动登记 | Stage 0 |
| P8 | `list_models()` 内部 `refresh_status()` 会写 `user_registry.json` | 代码 37 行 | 只读场景（容器/只读 HOME）失败；读操作有副作用 | Stage 0 |
| P9 | derive 缓存键不含父网格哈希/版本 | `_generate_cache_key` 只看 selection/wavelength | 父网格更新后复用陈旧派生结果 | Stage 0 |
| P10 | derive 大范围裁剪一次性物化包围盒 | `self.grid.flux_tensor[...]` | GB 级内存峰值 | Stage 1（改为分块写） |
| P11 | `default_registry.json` 是**占位数据**（`example-data-server.org`、假 md5） | 文件内容 | `marcs-v1` 状态可能与磁盘不符 | Stage 0（清理并迁移别名） |
| P12 | `setup.cfg` 依赖不全（缺 h5py/spectool/pyphot/extinction/matplotlib/tqdm），`python_requires>=3.6` 但代码用了 PEP 604 联合类型语法（需 3.10+） | 文件内容 | 新环境装不上/装错 | Stage 0 |
| P13 | lazy 句柄需显式 `close()`，无 `__del__`/finalizer | 代码 101–104 | Windows 上文件被占用；长时间运行句柄泄漏 | Stage 0（文档 + 可选 finalizer） |
| P14 | `to_hdf5` 无压缩/分块 | 代码 112–126 | 新网格体积偏大、lazy 切片慢 | Stage 1（v2） |
| P15 | 单点参数轴"碰巧可用" | `clip(idx,0,len-2)` 在 len=1 时得 −1 | 未来把固定参数做成 1 点轴会踩坑 | 设计上禁止 1 点轴 |

---

## 2. 候选光谱数据库技术调研

### 2.1 总览对比

| 维度 | BOSZ 2024 | PHOENIX (Göttingen) | BT-Settl (SVO) | APOGEE MARCS (SDSS DR17) | POLLUX |
|---|---|---|---|---|---|
| 官方入口 | MAST HLSP `archive.stsci.edu/hlsp/bosz` | `phoenix.astro.physik.uni-goettingen.de` → 数据在 `ftp.gwdg.de` | `svo2.cab.inta-csic.es/theory/newov2` | `sdss.org/dr17`（SAS） | `pollux.oreme.org` |
| 协议 | HTTPS 静态树 | HTTPS/FTP 静态树 | HTTP（SSAP + HTML 表单） | HTTPS/rsync/Globus | HTML 表单（CSRF） |
| 可枚举 | 目录索引 + 官方 bulk 脚本 | 目录索引 | SSAP `REQUEST=gettables` | 目录索引 | 无公开 API |
| 文件格式 | ASCII+gzip | FITS（flux only + 共享波长 FITS） | ASCII / VOTable | FITS（4D 立方 + 第二 HDU） | ASCII/FITS/VOTable（ZIP） |
| 单文件大小 | 44 KB (R500) … 24.8 MB (rorig) | 6.0 MB/模型 | 12.8 MB (ASCII) / 19.3 MB (VOTable) | 0.5–0.8 GB/立方 | 单谱 ZIP（~0.1 MB 起）；整 collection 25 MB–31.6 GB |
| 总量 | 628,620 谱 / 5,186,115 文件 / 12.7 TB | 27,704 谱 / 162.2 GiB | 13,722 谱（bt-settl）；446（cifist） | 59 TB（整个 speclib） | 25,213 谱 + 972 SED |
| 参数轴 | Teff, logg, [M/H], [α/M], [C/M], vmicro | Teff, logg, [Fe/H], [α/M] | Teff, logg, [M/H], [α/M]（cifist 仅 [M/H]=0） | Teff, logg, [M/H], [α/M], [C/M], [N/M], vmicro (+v sin i) | 按 collection 不同 |
| 网格规则性 | **不规则**（8.5% MARCS 洞） | **不规则**（低 logg 洞） | **不规则**（53% 组合有值） | 立方规则，洞由 RBF 填补；整体按 composition 文件枚举 | 多数规则，CMFGEN 不规则 |
| 分辨率可选 | R=500…50000 + rorig | HiRes 原生；MedRes R=10000 / Δλ=1 Å | 固定（按 collection） | 固定 R≈22,500 + 11 种 LSF 变体 | 固定（按 collection） |
| 许可 | **CC BY 4.0** | 无显式许可，要求引用 | 无显式许可，要求引用/致谢 | SDSS 致谢 + 引用（无显式许可） | **CC BY 4.0** |
| 自动抓取适宜度 | **高** | **高**（体积大） | **中**（文件大、无批量） | **中**（文件巨大、需子集） | **低（robots 禁止）** |

### 2.2 BOSZ 2024（第一优先级）

#### 入口与身份

- HLSP 页面：<https://archive.stsci.edu/hlsp/bosz>（旧 `prepds/bosz` 302 到此）。
- DOI：**10.17909/T95G68**；数据许可：**CC BY 4.0**。
- 页面标注：Released 2017-04-04，Updated 2024-07-16；2025-09-24 公告称已修复 OH⁺ 与氢线问题并建议重新下载。
- 论文：Mészáros et al. 2024, A&A 688, A197（DOI 10.1051/0004-6361/202449306）；Bohlin et al. 2017, AJ 153, 234。

#### 目录组织（实测）

```
https://archive.stsci.edu/hlsps/bosz/bosz2024/
├── r500/ r1000/ r2000/ r5000/ r10000/ r20000/ r50000/ rorig/
│   └── m+0.00/ m+0.25/ ... m-2.50/          # 14 个金属丰度目录
│       └── bosz2024_<atmos>_<teff>_<logg>_<metal>_<alpha>_<carbon>_<micro>_<insbroad>_<prod>.txt.gz
├── wavelength_grids/bosz2024_wave_r{500,...}.txt
├── download_scripts/hlsp_bosz_bosz2024_sim_<res>_<metal>_v1_bulkdl.sh
└── hlsp_bosz_bosz_sim_all_all_v1_readme.txt
```

文件名词法（官方）：

- `<atmos>`：`mp`=MARCS 平面平行、`ms`=MARCS 球对称、`ap`=ATLAS9 平面平行；
- `<teff>`：`t5000`/`t16000`；`<logg>`：`g+5.0`；`<metal>`：`m+0.00`；`<alpha>`：`a+0.00`；`<carbon>`：`c+0.00`；
- `<micro>`：`v0|v1|v2|v4`；`<insbroad>`：`r500…r50000|rorig`；`<prod>`：`resam|noresam|lineid`。

**实测可用文件**：

| 文件 | 大小 |
|---|---:|
| `r500/m+0.00/bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz` | 44,136 B |
| `r1000/..._r1000_resam.txt.gz` | 83,921 B |
| `r50000/..._r50000_resam.txt.gz` | 2,942,176 B |
| `rorig/..._rorig_noresam.txt.gz` | 24,823,981 B |
| `wavelength_grids/bosz2024_wave_r500.txt` | 7,500 行，500 → 319,724.43 Å，`Δlnλ=8.6153e-4` |

#### 文件内容

- `_resam.txt.gz`：**2 列、无表头、7500 行**（R=500），列 = `H`（Eddington 一阶矩）与 continuum；波长不写在文件里，需配 `wavelength_grids/bosz2024_wave_r<res>.txt`。
- `_rorig_noresam.txt.gz`：**3 列** = 波长(Å), `H`, continuum。
- `_lineid.txt.gz`：3 列 = 波长, line ID, 等值宽。
- 单位：`erg s⁻¹ cm⁻² Å⁻¹`；文档换算 **F = 4πH**；属于**恒星表面通量**，非归一化。
- 低分辨率文件的"零化"规则：原始通量 < 1e-6 时，flux 记 0、continuum 记 1（实测 500 Å 附近前几行为 `0 1`）。**这会在 log10 时变成 −∞，预处理必须处理。**

#### 参数网格

- 336 个化学成分 = 14 [M/H]（−2.50…+0.75, 0.25）× 4 [α/M]（−0.25…+0.50, 0.25）× 6 [C/M]（−0.75…+0.50, 0.25）。
- Teff：2800–16000 K（MARCS 段 2800–8000，ATLAS9 段 7500–16000；低 Teff 步长 100 K，中段 250 K，>12500 K 500 K）。
- logg：−0.5…+5.5，步长 0.5，**下限随 Teff 抬高**（Eddington limit）。
- vmicro：0, 1, 2, 4 km/s。
- 每 composition 495 个 (Teff, logg) 对（322 MARCS + 173 ATLAS9）。
- **不规则**：108,192 个 MARCS 大气中 9,165 个未收敛（8.5%），对应谱**不发布**。实测 `ms_t4000_g+4.5` 404、`mp_t4000_g+4.5` 200、`ms_t4000_g+3.0` 200，说明 `mp/ms` 前缀本身也随 logg 变化，**不能靠拼文件名枚举**。

#### 发现机制（推荐）

不要抓 45,000 行的 HTML 目录索引，直接用官方生成的 bulk 脚本：

```
https://archive.stsci.edu/hlsps/bosz/bosz2024/download_scripts/hlsp_bosz_bosz2024_sim_r500_m+0.00_v1_bulkdl.sh
```

实测 10,856,374 B，含 **45,724 条 `curl`**，每条同时给出相对路径和 URL：

```sh
curl -f --create-dirs --output "r500/m+0.00/bosz2024_ms_t4500_g+3.0_m+0.00_a+0.50_c+0.50_v0_r500_resam.txt.gz" \
  "https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_ms_t4500_g+3.0_m+0.00_a+0.50_c+0.50_v0_r500_resam.txt.gz"
```

它是**权威清单**：只列出真实存在的文件，天然绕过 8.5% 的洞，且可按 `<res>`×`<metal>` 增量获取（14×8=112 个脚本，每个 ≤ ~11 MB）。

#### 体积与我们关心的子集

- 全库：628,620 谱、5,186,115 文件、12.7 TB（gzip）。
- 用户示例 `teff=(3500,8000), logg=(0,5), metallicity=(-1,0.5)`，默认 α=0、C=0、v=2、R500：
  - 实测 m+0.00 单金属丰度命中 **229** 个文件；7 个金属丰度 ≈ **1603 个谱 ≈ 71 MB**（gzip）。
  - HDF5 大约 1603×7500×4 B ≈ **48 MB** 未压缩，压缩后预计 25–35 MB。
  - 同样选择换 R5000：≈135 MB；R50000：≈4.7 GB；rorig：≈40 GB。
  - 若放开全部 α/C（24 个 composition）：≈38,000 谱 ≈ 1.7 GB（R500），应作为显式 opt-in。

#### 版本与风险

页面公告 2025-09-24 重算，但实测样本文件 `Last-Modified: Thu, 22 May 2025 16:04:51 GMT`，页面的 "Updated" 仍写 2024-07-16。**无法从页面确定当前对象是否已包含修复**。设计上必须：

- 记录每个文件的 `ETag`/`Last-Modified`/`size`/`sha256`；
- 把 `archive_revision` 作为可配置、可探测的版本键；
- 提供 `--refresh` 与"内容探针"（例如检查 300–450 nm 的 OH⁺ 吸收强度）作为可选的完整性/版本检查。

### 2.3 PHOENIX（Göttingen；SVO 需澄清）

#### 事实修正

**SVO 不托管 Husser et al. (2013) 的 `PHOENIX-ACES-AGSS-COND-2011`。** SVO 的 71 个理论谱 collection 中只有 Allard 系列（`BT-Settl*`、`BT-NextGen*`、`BT-Cond`、`BT-Dusty`、`NextGen`、`DRIFT-PHOENIX` 等）。因此"PHOENIX 从 SVO 下载"这条路线不成立，应直接对接 Göttingen/GWDG。

#### Göttingen 入口与结构

- 说明页：<https://phoenix.astro.physik.uni-goettingen.de/>（页面本身不含数据）。
- 数据：`https://ftp.gwdg.de/pub/misc/phoenix/`（FTP 与 HTTPS 均可）。
- 结构：

```
HiResFITS/
├── WAVE_PHOENIX-ACES-AGSS-COND-2011.fits         # 12,556,800 B, 1,569,128 点, UNIT=Angstrom
└── PHOENIX-ACES-AGSS-COND-2011/
    ├── Z-0.0/  Z+0.5/  Z-1.0/ ... Z-4.0/          # 9 个 [Fe/H]
    └── Z-0.0.Alpha=+0.20/ ...                     # 43 个 α 子网格
        └── lte03900-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
```

- 文件名：`(n)lte<Teff:5位>-<logg 取负 2 位小数>-<[M/H]>.<grid>-HiRes.fits`；**不是** `.HR.fits`（该写法 404）。
- 单文件 **6,287,040 B**，`NAXIS1=1,569,128`，只有 flux（无波长轴），第二 HDU 是 83 行丰度表。
- 共享波长网格覆盖 **500–54,999.75 Å**：3000–25000 Å 采样约 R≈5×10⁵，25000 Å 以上约 2×10⁵（λ/Δλ 的实测分段值不同，论文 Table 2 对红外写 R≈10⁵，与实测采样不一致，引用时需注明）。
- `BUNIT='erg/s/cm^2/cm'`，**恒星表面通量**；`F = 4πH` 不适用（这里直接是 Fλ）。
- 头里的 `PHXMASS`/`PHXLUM` 单位标注有误（实际是 g 和 erg/s），不要信标签。

#### 参数与体积

- Teff 2300–7000（步长 100）+ 7200–12000（步长 200），共 73 个；logg 0.0–6.0（0.5）；[Fe/H] −4.0…+1.0（9 个）；[α/M] −0.2…+1.2（仅 −3≤[Fe/H]≤0 且 3500–8000 K）。
- 全 HiRes：**27,704 个文件 / 174,174,284,160 B（162.2 GiB）**，52 个子目录。
- 不规则：`Z-0.0` 缺 108/949 个格点（低 logg 热端），`Z-4.0` 另有零散缺失。
- 中分辨率备选：`MedResFITS/R10000FITS/*.zip`（51 个 zip，每个 ~588 MB，17.53 GiB 总）、`A1FITS/*.zip`（~197 MB/zip，5.87 GiB 总）。注意 zip 内成员仍叫 `...-HiRes.fits`，**不是** HiRes 数据。

#### 许可

站点与 `welcome.msg` 均无显式许可，只要求引用 **Husser et al. 2013, A&A 553, A6**。再分发条款不明确。

### 2.4 BT-Settl（SVO）

#### 入口与 collection

- 模型页：`https://svo2.cab.inta-csic.es/theory/newov2/index.php?models=bt-settl`（及 `-cifist`、`-agss`、`-gns93`、`-2014`）。
- **没有** `bt-settl-2015`；Baraffe et al. 2015 对应的 CIFIST2011-2015 在 SVO 上最接近 `bt-settl-cifist`。
- 访问是两步、且**只有 SSAP**（无 TAP、无 tar、无 FTP）：
  1. `GET ssap.php?model=bt-settl` → 4,537,088 B VOTable，**13,722 行**，每行含 `teff/logg/meta/alpha` 与 `Access.Reference`（内嵌 `fid`）。
  2. `GET ssap.php?model=bt-settl&fid=806&format=ascii|votable` → 单谱。
- **服务端不做过滤**：`&teff=...&logg=...` 被忽略，必须客户端过滤。`fid` 是唯一稳定句柄，SVO 不暴露文件名。

#### 文件与参数

- ASCII：8 行自描述头 + 2 列，实测 **12,788,524 B / 387,520 行**，0–9,992,266 Å（<640 Å 为零填充；VOTable 把极蓝端写成重复的 0.000），Å（air），`erg cm⁻² s⁻¹ Å⁻¹`，**表面通量**（∫F dλ ≈ σT⁴）。实测采样：3000–6000 Å 中位 R≈1.05×10⁵，6000–10000 Å 中位 R≈1.7×10⁵，1–3 µm 中位 R≈1×10⁵；服务端不能改分辨率。
- VOTable：19,294,984 B；`format=fits` 会静默返回 VOTable。
- 服务端固定采样，不能请求分辨率；无批量下载。
- `bt-settl` 实际覆盖 Teff 400–70,000 K（**一半行 >7000 K，超出已发表网格**），logg −0.5…6，[M/H] −4…+0.5，α −0.2…+0.6；12,887/24,332 个三元组有值。
- **应优先用 `bt-settl-cifist`**：446 个谱、Teff 1200–7000、logg 2.5–5.5、[M/H]=0、α=0，正好是 Baraffe et al. (2015) 的规范网格。
- 单谱大（12.8 MB），446 个全下 ≈19 GB（ASCII）；必须按参数子集裁剪。

#### 许可

无显式数据许可；要求致谢 SVO（grant PID2023-146210NB-I00）并引用 Allard et al. 2012/2013 等。

### 2.5 APOGEE MARCS（SDSS DR17）

#### 入口与结构（实测）

- 规范文档写 `https://data.sdss.org/sas/dr17/...`，但本机网络下 `data.sdss.org` 超时；**DR17 官方镜像 `https://dr17.sdss.org/sas/dr17/...` 可用且路径一致**。
- `apogee/spectro/speclib/` 只有三个子树：`atmos/`、`linelists/`、`synth/`。
- 合成谱（ASPCAP 训练网格）：

```
speclib/synth/synspec/marcs/
├── solarisotopes/sdF_200921lte/  sdGK_...  sdM_...
└── giantisotopes/sgGK_...  sgM_...
    └── am02cm02np00vp03.fits     # 一个 (α,C,N,vmicro) 节点一个文件
```

文件名用 `a/c/n/v` + 符号 + 两位补零数字编码 4 个维度，例如 `am02cm02np00vp03`。**SDSS 没有公开 digit 到物理值的换算规范**：`v` 的 `vp03…vp48` 与 vmicro 0.3…4.8 明显是 ×10，但 `a/c/n` 的缩放（0.1 还是 0.25 步长）无法从文件名或 FITS 头直接确认。实现时必须：(a) 从官方 planfile 或 `apogee.speclib.rbf.getname(prefix, am, cm, nm, vt)` 的参数来源确认真实取值；(b) 只把文件名当"选择键"，不当作科学参数。`[M/H]` 不在文件名里，它是每个文件内部的轴。

- `sedF` 目录实测有 **2,001 个** `*.fits`；每文件 802,586,880 B（其他 class 为 501,621,120 B）。
- `turbospec/marcs/` 是补充的 Turbospectrum 20 网格；`atmos/marcs/MARCS_v3_2016/` 才是规则、文档化的大气网格（381,000 模型 / ~1 TB，Teff 2500–8000、logg −0.5…5.0、[Fe/H] −2.5…+1.0、[α/Fe]/[C/Fe] −1…+1）。

#### 文件内部（实测 FITS 头）

```
NAXIS=4
NAXIS1=38001  CTYPE1='WAVELENGTH' CRVAL1=15100.0 CDELT1=0.05
NAXIS2=11     CTYPE2='TEFF'       CRVAL2=5500.0  CDELT2=250
NAXIS3=8      CTYPE3='LOGG'       CRVAL3=1.5     CDELT3=0.5
NAXIS4=15     CTYPE4='M_H'        CRVAL4=-2.5    CDELT4=0.25
```

- 第 1 个 HDU 是绝对通量（实测 ~9.35e4 erg/s/cm²/Å 量级），第 2 个 HDU 是同形状的归一化/连续谱（实测 ~0.98），无 `EXTNAME`。
- 因此**一个 800 MB 文件 = 38001×11×8×15 = 1,320 条谱的一次性获取**；`[M/H]` 是文件内轴，`[α/M]/[C/M]/[N/M]/vmicro` 由文件名枚举。
- 观测波段：15,140–16,940 Å，R≈22,500；合成文件原始采样 Δλ=0.05 Å，`_lsf*` 变体是卷积到 APOGEE LSF 的版本。

#### 体积与获取

- `speclib` 全树：1,404 目录 / 1,923,663 文件 / **59 TB**。
- 可用 `wget`（SAS）、`rsync://dtn.sdss.org/dr17/...`（去掉 `sas`）、Globus `sdss#public`。
- 对一个 3D 子网格（某 composition + 某 class），下载 1 个 0.5–0.8 GB 文件即可；默认绝不能整库下载。

#### 许可

SDSS 无显式开放许可，要求致谢 + 引用 DR17 论文（Abdurro'uf et al. 2022, ApJS 259, 35, DOI 10.3847/1538-4365/ac4414）。

### 2.6 POLLUX

- 现行官方入口：**<https://pollux.oreme.org/>**（V13）。
  - `pollux.eu` 已变成待售域名（301 到域名交易页）；
  - `pollux.oca.eu` DNS 可解析但连接超时；
  - 旧论文里的 `pollux.graal.univ-montp2.fr` 已不可达。
- 内容：25,213 条合成谱 + 972 个 SED，24 个公开 collection（AMBRE/MARCS、BT-Dusty、CMFGEN、STAGGER、POPSYCLE、RSG、ZeeTurbo、WR 等），R 从 2×10⁴ 到 >3×10⁵，按 collection 固定。
- 谱用不透明 key 标识，例如 `G_3d4881g2.00z0.00_a0.00c0.00n0.00o0.00_mbol5.4_VIS_V9.spec`；下载是 `POST /spectra/<key>/download/`（需 CSRF），返回 ZIP。
- 访问：
  - VO SSAP/TAP **当前 503**（2026-06-01 起"OV services on hold"）；
  - 无公开 API；实际是 Django 表单 + CSRF + POST 下载 ZIP；无 `fid` 式直接 URL；
  - **`robots.txt` 对 `curl`/`wget`/`python-requests`/`Scrapy`/`Selenium` 等显式 `Disallow: /`**；
  - 服务处于"最小维护"（~0.2 FTE）。
- 许可：**CC BY 4.0**；要求引用 Palacios et al. 2010, A&A 516, A13，并逐字致谢 LUPM/OREME。
- 结论：**本阶段不做自动 downloader**。建议 (a) 提供"手工导出文件导入"适配器（用户自行从网页导出 ASCII/FITS，工具只做解析与建网格），或 (b) 取得书面许可后再实现限速、可缓存的 CSRF 流程。

### 2.7 优先级建议与理由

| 排名 | 数据库 | 理由 | 主要障碍 |
|---|---|---|---|
| 1 | **BOSZ 2024** | 静态 HTTPS + 官方 bulk 清单 + 共享波长网格 + 单文件极小 + 参数覆盖广 + CC BY 4.0 | 8.5% 洞需并集/NaN；2025 重算版本归属不确定 |
| 2 | **PHOENIX (Göttingen)** | 官方静态树、命名规范、FITS 简单、分辨率选择现成（HiRes / R10000 / A1） | 162 GiB；无批量；许可不明确 |
| 3 | **BT-Settl (SVO)** | 唯一官方入口、SSAP 可枚举、cifist 子集干净 | 单谱 12.8 MB、无批量、无服务端过滤、无显式许可 |
| 4 | **APOGEE MARCS** | 规则 4D 立方、H 波段高分辨率、一个文件包 1,320 条谱 | 文件 0.5–0.8 GB、59 TB 全树、波段窄、许可仅致谢 |
| 5 | **POLLUX** | 科学价值高、CC BY 4.0 | robots 禁止自动抓取、VO 503、无 API、维护薄弱 |

---

## 3. Downloader / Archive Adapter 架构

### 3.1 分层

```
┌─────────────────────────────────────────────────────────┐
│ 用户层: SpecGrid.from_archive(...) / ssm CLI            │
├─────────────────────────────────────────────────────────┤
│ 编排层: archive/api.py  (selection → plan → fetch →     │
│         preprocess → write → register)                   │
├──────────────────────────┬──────────────────────────────┤
│ 适配层: ArchiveAdapter    │ 预处理层: Preprocessor        │
│  (bosz/phoenix/btsettl/   │  (单位/重采样/建张量/写 HDF5) │
│   apogee/pollux)          │                              │
├──────────────────────────┴──────────────────────────────┤
│ 基础设施: HttpFetcher / CacheStore / Manifest / Lock     │
└─────────────────────────────────────────────────────────┘
```

**硬性约束**：`SpecGrid.py` 与 `specmodel.py` **不得**在模块顶层 import `requests`/`archive.*`；`SpecGrid.from_archive` 内部用函数级 `from .archive.api import ...`，保证核心插值模块在无网络依赖时可 import。

### 3.2 核心数据结构

```python
# stellarSpecModel/archive/base.py
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping, Sequence, Literal
import numpy as np

@dataclass(frozen=True)
class AxisSpec:
    name: str                         # 规范名: "teff" | "logg" | "feh"
    unit: str                         # "K" | "cm/s2" | "dex"
    native: str                       # 归档原名: "TEFF" | "M_H"
    aliases: tuple[str, ...] = ()     # ("metallicity", "m_h", "fe_h")

@dataclass(frozen=True)
class ArchiveSpec:
    name: str                         # "bosz2024"
    display_name: str
    homepage: str                     # 官方入口
    doi: str | None
    license: str
    citations: tuple[str, ...]
    axes: Mapping[str, AxisSpec]      # 本适配器可提供的插值轴
    resolutions: Mapping[str, str]    # {"R500": "...", ...}
    flux_kind: Literal["surface", "observed"]
    wave_medium: Literal["air", "vacuum", "mixed"]
    supports_partial: bool            # 是否允许洞/缺组合

@dataclass(frozen=True)
class RemoteFile:
    key: str                          # 稳定 id（相对路径即可）
    url: str
    size: int | None                  # 清单中已知则填
    params: Mapping[str, float]       # 规范名 → 值
    attrs: Mapping[str, str]          # atmosphere/product/class...
    resolution: str

@dataclass(frozen=True)
class Selection:
    ranges: Mapping[str, tuple[float, float]]
    fixed: Mapping[str, float]
    resolution: str
    extras: Mapping[str, str] = field(default_factory=dict)

@dataclass
class Manifest:
    archive: str
    release: str
    files: tuple[RemoteFile, ...]
    fingerprint: str                  # sha256(sorted keys+urls)
    source_urls: tuple[str, ...]
    created: str

class ArchiveAdapter(abc.ABC):
    spec: ArchiveSpec
    @abc.abstractmethod
    def discover(self, selection: Selection, cache: "CacheStore") -> Manifest: ...
    @abc.abstractmethod
    def fetch(self, manifest: Manifest, fetcher: "HttpFetcher") -> dict[str, Path]:
        """返回 {RemoteFile.key: 本地路径}，便于 read() 取回参数。"""
    @abc.abstractmethod
    def read(self, remote: "RemoteFile", path: Path) -> Iterator["RawSpectrum"]:
        """一个文件可能含多条谱（如 APOGEE 4D 立方），统一用迭代器返回。"""
```

```python
@dataclass
class RawSpectrum:
    wave: np.ndarray                  # Å, 升序
    flux: np.ndarray                  # erg/s/cm2/AA, 线性
    continuum: np.ndarray | None
    wave_medium: Literal["air", "vacuum", "mixed"]
    flux_kind: Literal["surface", "observed"]
    params: Mapping[str, float]
    source: "SourceRef"               # url/checksum/size/last_modified
    meta: Mapping[str, str]
```

设计要点：

- `read()` **只负责格式解析与物理量还原**（H→F、单位、波长介质），不做重采样、不做插值。
- 每个适配器独立实现 `discover/fetch/read`，但输出统一为 `RawSpectrum`。
- 适配器不感知 HDF5 与 `SpecGrid`，便于单测。

### 3.3 自动发现（三种模式）

| 模式 | 适用 | 做法 |
|---|---|---|
| A. 官方生成清单 | BOSZ | 下载 `download_scripts/..._<res>_<metal>_v1_bulkdl.sh`，正则解析 `--output "<rel>" "<url>"` → `RemoteFile`（同时绕过洞） |
| B. 目录索引 | PHOENIX、APOGEE | 解析 Apache autoindex，按文件名正则提取参数；用 `HEAD`/`Range` 补 `size`；目录索引可缓存 |
| C. 目录服务 | BT-Settl/SVO | 一次 `ssap.php?model=X` 取 VOTable → `(teff,logg,meta,alpha) → fid` 映射；后续按 `fid` 取谱 |

BOSZ 的解析伪代码：

```python
LINE = re.compile(r'--output "([^"]+)" "([^"]+)"')
NAME = re.compile(r'bosz2024_(mp|ms|ap)_t(\d+)_g([+-]\d\.\d)_m([+-]\d\.\d\d)'
                  r'_a([+-]\d\.\d\d)_c([+-]\d\.\d\d)_v(\d)_r(\d+|orig)_(\w+)\.txt\.gz')
```

`discover()` 只下载清单（BOSZ 每个 res+metal ≤11 MB；PHOENIX 目录页 ~几十 KB；SVO 每个 collection 4.5 MB），**不下载任何谱**。

### 3.4 按参数范围选择下载文件（选择下推）

原则：**能用文件名判断的，绝不下载后再判断**。

- BOSZ：`teff/logg/metal/alpha/carbon/micro/res` 全在文件名里 → 先过滤，后下载。
- PHOENIX：`teff/logg/FeH/alpha` 全在文件名/目录名里 → 先过滤。
- SVO：参数在 VOTable 行里，`fid` 只是句柄 → 先过滤行，再按 `fid` 取谱。
- APOGEE：`[M/H]` 是文件内轴 → 只能在下载后裁剪，但 `(α,C,N,vmicro)` 与 class 可用于选文件。

选择语义：

```python
def matches(params, selection) -> bool:
    for k, (lo, hi) in selection.ranges.items():
        if not (lo - eps <= params[k] <= hi + eps):
            return False
    for k, v in selection.fixed.items():
        if not np.isclose(params[k], v):
            return False
    return True
```

`eps` 取半步步长（如 1e-6 或 0.125×step），避免浮点字符串解析误差。

### 3.5 下载缓存、断点续传、完整性、重试

**缓存布局**（默认 `~/.stellarSpecModel/archive/`，可用 `stellarSpecModel_archive_PATH` 覆盖）：

```
archive/
└── bosz2024/
    └── 2024/                       # archive release
        ├── manifests/
        │   └── r500.m+0.00.<sha256:12>.json      # Manifest 序列化
        ├── raw/
        │   └── r500/m+0.00/bosz2024_....txt.gz
        └── state/
            └── files.jsonl          # 每行: key,url,size,sha256,etag,last_modified,status
```

**下载器**（`archive/http.py`）：

```python
class HttpFetcher:
    def __init__(self, *, workers=8, timeout=(10, 60), retries=5,
                 backoff=(1, 2, 4, 8, 16), rate_limit=None,
                 user_agent=None, offline=False): ...

    def fetch(self, files: Sequence[RemoteFile], dest_root: Path,
              progress=True) -> dict[str, Path]: ...
```

行为规范：

| 需求 | 实现 |
|---|---|
| 断点续传 | 写 `<name>.part`；有 `.part` 时 `Range: bytes=<size>-`；校验 `Content-Range` 起点；完成后 `os.replace` 原子改名 |
| 完整性 | 优先用归档提供的 sha1/sha256（SDSS 有 `.sha1sum`）；BOSZ 无逐文件校验 → 首次下载后本地计算 sha256 记入 `state/files.jsonl`，并提供 `--verify` 全量复核 |
| 重试 | 仅对幂等 GET；连接错误/5xx/429 重试；404 不重试（记录为 missing，允许洞）；指数退避 + 抖动 |
| 限速 | 全局 token bucket + 每主机并发上限；SVO/POLLUX 默认 2 并发、≥1 s 间隔；MAST/GWDG 可 8 并发 |
| 压缩 | 请求头显式 `Accept-Encoding: identity`，避免 `.gz` 被二次压缩；下载后按魔数判断是否 gzip |
| 镜像 | `RemoteFile.url` 之外提供 `mirrors` 列表；按顺序尝试，记录成功主机；SDSS 默认 `dr17.sdss.org`，`data.sdss.org` 作为备选 |
| 原子性 | `.part` → `os.replace`；manifest 最后写；失败不留下"看起来完整"的文件 |
| 空闲 | `offline=True` 时只用缓存，缺文件直接报 `OfflineError` |

**并发与一致性**：同一 `(archive, release, res, metal)` 清单只允许一个进程构建（`state/*.lock`，`fcntl.flock` 或 `msvcrt` 回退）；其他进程等待或直接复用。

### 3.6 版本管理与增量

三层版本：

1. **archive release**：`bosz2024` / `phoenix-aces-2011` / `svo-bt-settl-cifist` / `sdss-dr17`；由适配器常量给出。
2. **archive revision**：对于内容会变的归档，记录可探测的修订：
   - BOSZ：页面公告日期 + 逐文件 `ETag/Last-Modified` 指纹；
   - PHOENIX：目录 mtime / 固定 `PHXVER`；
   - SDSS：DR 号即版本；
   - SVO：SSAP 清单的 `sha256`。
3. **本地构建版本**：`manifest_hash + preprocessing_version + selection_hash` → 决定 HDF5 id 与是否需要重建。

**增量预处理**：

```
每个谱 → 预处理结果缓存 <raw_sha256>_<preproc_hash>.npz
                （wave_hash, log_flux float32, valid 片段, continuum?）
```

- 再次构建同一网格时，只对新文件做重采样；
- HDF5 重建仍是整体写（`SpecGrid` 是密集张量），但可以用"逐节点分块写"避免 GB 级内存峰值；
- `--incremental` 若 `grid_hash` 未变则直接复用已有 HDF5。

### 3.7 错误模型

```
ArchiveError
├── UnknownArchiveError
├── SelectionError            # 参数范围非法/超出归档覆盖
├── DiscoveryError            # 清单不可达/解析失败
├── DownloadError             # 网络/校验失败（可重试耗尽）
│   ├── ChecksumMismatchError
│   └── IncompleteDownloadError
├── OfflineError
├── ParseError                # 文件格式不符合预期
└── GridBuildError            # 轴冲突/无有效谱/内存超限
```

所有异常带 `archive/url/key` 上下文；CLI 输出可读信息 + `--debug` 打栈。

### 3.8 安全与合规

- 只允许 `https`（PHOENIX 的 `ftp://` 仅作备选，需显式开启）。
- URL 必须落在适配器声明的主机白名单内（防 manifest 注入 SSRF）。
- 不执行归档提供的脚本（BOSZ 的 `.sh` 只**解析**，不运行）。
- 不反序列化 pickle；manifest 用 JSON。
- 每个归档在 `ArchiveSpec.license/citations` 里声明许可；`from_archive` 在首次使用某归档时打印一次引用与许可提示（可 `--quiet` 关闭）；**包本身不 redistribut 原始数据**。

---

## 4. Preprocessor 架构

### 4.1 流程

```
RawSpectrum(s)
   │ 1. 物理量规范化 (H→F, 单位, 波长介质)
   ▼
NormalizedSpectrum
   │ 2. 波长网格决策 (native | R | Δlnλ | 显式数组) + 裁剪
   ▼
ResampledSpectrum  (线性通量上重采样, 再取 log10)
   │ 3. 轴推断 + 洞/重复检测
   ▼
DenseTensorBuilder
   │ 4. 写 HDF5 v2 + 计算 grid_hash + 注册 registry
   ▼
SpecGrid
```

### 4.2 单位、波长体系、通量类型

| 归档 | 原始列 | 还原规则 | 波长介质 | 通量类型 |
|---|---|---|---|---|
| BOSZ 2024 | `H`, continuum | `F = 4πH` | >200 nm 为 air，<200 nm 为 vacuum（文档） | surface |
| PHOENIX HiRes | `Fλ` | 直接使用 | vacuum（ACES 约定；实现时以 `WAVE` 文件头与官方说明核对） | surface |
| BT-Settl (SVO) | `Fλ` | 直接使用 | air（SVO 页面明示） | surface |
| APOGEE synspec | HDU0 绝对通量 / HDU1 归一化 | 用 HDU0；HDU1 仅作参考 | vacuum（SDSS 约定；实现时核对） | surface |
| POLLUX | `flux`, `normalized_flux` | 二选一，由用户声明 | air（header `column1_unit='A'`） | 未明示（需用户确认） |

统一内部表示：

- 波长：**Å**；`wave_medium` 记录 `air|vacuum|mixed`，**不做隐式 air↔vacuum 转换**（如需转换，用 `spectool.spec_func.air2vac`，并在 metadata 记录转换）。
- 通量：**erg s⁻¹ cm⁻² Å⁻¹**（Fλ），**线性**存储于 `RawSpectrum`，写 HDF5 前统一取 `log10`。
- `flux_kind`：`surface`（面通量，SED 合成时再乘 `(R/d)²`）或 `observed`（已稀释）。**绝不混用**；若归档给的是归一化谱，必须 `flux_kind="normalized"` 并在 metadata 显式标注，禁止当作绝对通量。

`continuum` 处理：默认丢弃；`store_continuum=True` 时写到 `/continuum`（同样 log10），供后续归一化/诊断使用。

### 4.3 分辨率与重采样

- **复用** `spectool.pyrebin.rebin_padvalue`（与 `SpecModel.derive` 完全一致的算法），不引入第二套重采样。
- 顺序：`linear flux → rebin → log10`；**不要**在 log 空间重采样（会破坏通量守恒）。
- 波长网格规格 `WavelengthSpec`：

```python
@dataclass(frozen=True)
class WavelengthSpec:
    kind: Literal["native", "R", "dln", "linear", "array"]
    value: float | np.ndarray | None
    range: tuple[float, float] | None
```

  - `native`：直接用归档给的公共波长网格（BOSZ resam 文件、PHOENIX 共享 WAVE）；
  - `R`：`Δlnλ = 1/R`，`λ_i = λ_min·exp(i·Δlnλ)`；
  - `dln`：显式对数步长；
  - `linear`：线性步长；
  - `array`：用户给定数组。
- 默认策略（按归档，避免"一刀切"）：
  - BOSZ `R500`：`native`（7500 点，零重采样）；
  - BOSZ `R5000+`：`native`；
  - PHOENIX：`native` 太密（1.57M 点）→ 默认 `dln=1e-4`（R=10000），可配；
  - BT-Settl：`dln=1e-4`（先裁到 `wave_range` 再重采样，避免对 38 万点做全量 rebin）；
  - APOGEE：`native`（Δλ=0.05 Å 线性），或 `linear` 到用户网格。
- 重采样前先 `wave_range` 裁剪；重采样后再次校验 `λ` 单调、无 NaN。
- **越界填充**：`rebin_padvalue` 对超出模板范围返回边界值；预处理阶段应先把目标网格限制在源波长范围内，避免边缘伪影。

### 4.4 归一化与绝对通量

- 默认**保留绝对（面）通量**，与现有 MARCS/BTCond 网格一致（`SED_model` 直接乘 `(R/d)²` 和消光）。
- 若用户要"连续谱归一化"网格，提供 `normalize="continuum"`：`F_norm = F / continuum`，并写 `flux_kind="normalized"`, `flux_scale="log10"`；`get_flux` 返回值即归一化谱，文档需明确。
- 对 BOSZ，`continuum` 列可直接用于该模式；对 PHOENIX/SVO 没有 continuum 列，需用 `spectool` 的伪连续谱拟合（可选，默认关闭）。

### 4.5 缺失参数组合、不规则网格

- 轴取值 = 选中文件参数的**并集**（排序去重）。
- 张量初始化为 `NaN`；每个成功解析的谱填入对应索引。
- `valid_mask[i,j,k] = np.all(np.isfinite(log_flux))`。
- 洞（洞 = 没有文件，或文件解析失败）→ 保持 NaN，mask=False。
- `allow_partial=False` 时，若 `valid_mask` 中有 False 则 `GridBuildError` 并列出缺失参数组合。
- **不插值补洞**：这是科学正确性问题；由用户在 `get_flux` 时得到"physical hole"异常，或后续显式选择更小的范围。

**BOSZ 的零通量问题（必须处理）**：

- resam 文件把 <1e-6 的通量记为 0；`log10(0) = -inf` 会污染插值。
- 处理策略（`zero_policy`）：
  1. `truncate`（默认）：对每个谱求"有效波长区间"（`flux > 0` 且 `continuum > 0`），取所有选中谱的**交集**作为网格波长范围；若交集太窄（< 请求范围的 80%）则警告。
  2. `floor`：把 0 替换为 `1e-30 × median(flux[flux>0])`，再取 log10；同时在 `/wave_valid` 标记（v2 可选数据集）。
  3. `nan`：把该谱的该波长设为 NaN → 整节点 mask=False（最保守，通常过严）。
- 默认 `truncate`，并在 metadata 记录 `zero_count` 与被裁掉的区间。

### 4.6 多维参数与固定维度

五个候选库都有 >3 个物理维度，但用户示例只需要 3 根插值轴。统一策略：

- **插值轴** = `(teff, logg, feh)`（白矮星类归档可为 `(teff, logg)`），由 `ArchiveSpec.axes` 声明。
- **固定维度** = `alpha, carbon, nitrogen, vmicro` 等：一次构建只取一个值，写入 `metadata.fixed_parameters`（JSON）与 `grid_parameters`（逐节点常量列，v2）。
- 若用户传入固定维度的列表（多值）：
  - v1：明确 `NotImplementedError`，提示"请分别构建，或用 `combine='family'`（v2）"；
  - v2：`GridFamily`（`dict[composition] -> SpecGrid`），仍不改变 `SpecGrid` 本身。
- 好处：`get_flux(teff=..., logg=..., feh=...)` 的调用方式与现有网格完全一致；不会出现"必须传 6 个参数"的破坏性变化。
- 轴名映射：用户 `metallicity/m_h/fe_h` → 规范轴 `feh`。**必须记录**该轴在 BOSZ 中实际是 `[M/H]`（全部金属，非仅 Fe），在 metadata 写 `abundance_scale="[M/H] (all metals, solar-scaled)"`，避免科学误用。

### 4.7 元信息保存（provenance）

每个 HDF5 至少保存：

- 归档身份：`archive`, `archive_release`, `archive_revision`, `homepage`, `doi`, `license`, `citations`；
- 选择：`selection`（JSON：范围、固定值、分辨率、波长规格）；
- 清单：`manifest_hash`，以及 `/provenance/files`（逐文件 `key/url/size/sha256/last_modified`）；
- 处理：`preprocessing_version`, `wavelength_spec`, `zero_policy`, `n_files`, `n_nodes`, `n_valid`, `n_zero_clipped`；
- 结果：`grid_hash`（对 `wave+axes+flux_tensor` 的 sha256）、`created`。

### 4.8 如何复用现有插值（明确不做的事）

- 不实现第二套 `RegularGridInterpolator`、不实现第二套 rebin。
- 不修改 `get_flux` 的数学语义；只允许：
  - 读取 `flux_scale`/`flux_units` 做**校验**（若 `flux_scale != "log10"` 则报错，而不是猜）；
  - 若存在 `fixed_parameters` 且用户未传对应 kwarg，则填充默认值（可选，v2）；
  - 对单点轴给出明确错误（而不是"碰巧对"）。
- 预处理只负责"把外部数据变成 SpecGrid 能吃的张量"。

---

## 5. HDF5 数据格式设计

### 5.1 现状缺口

| 语义 | v1 是否有 | 后果 |
|---|---|---|
| `flux_scale`（log10/linear） | ❌ | 只能靠约定；接入 Fν 或归一化谱会静默错 |
| `flux_units` | ❌ | 无法校验 |
| `flux_kind`（surface/observed/normalized） | ❌ | SED 合成会误用 |
| `wavelength_units` / `wave_medium` | ❌ | air/vacuum 混用 |
| `grid_parameters` 持久化 | ❌（`to_hdf5` 丢） | 原始元信息丢失 |
| `archive/release/revision` | ❌ | 无法复现/增量 |
| `manifest_hash` / `grid_hash` | ❌ | 无法判断是否需要重建 |
| 压缩/分块 | ❌ | 体积大、lazy 切片慢 |
| 固定参数 | ❌ | 多维度无法表达 |

### 5.2 v2 布局（向后兼容）

v1 读取器只依赖 `wave`、`flux_tensor`、`valid_mask`、`axes/*`、属性 `axis_names`，所以 v2 **只增不改**：

```
/                                      (root attrs, 见下表)
├── wave                               float64 (nwave,)
├── axes/<name>                        float64 (n_i,)
├── flux_tensor                        float32 (n_0,...,n_k,nwave)  log10(F)
├── valid_mask                         bool    (n_0,...,n_k)
├── grid_parameters/<name>             float64/str (n_0,...,n_k)
├── continuum        (optional)        float32 (n_0,...,n_k,nwave)  log10
├── wave_valid       (optional, v2.1)  bool    (n_0,...,n_k,nwave)
├── provenance/
│   ├── files                          (并行数组或 compound)
│   └── attrs: manifest_url, fetched_at, ...
└── history        (optional)          str/JSON, 追加式处理记录
```

根属性（新增部分用 ✅ 标注）：

| 属性 | 类型 | 说明 |
|---|---|---|
| `format_version` | int | `2` |
| `id` / `kind` / `axis_names` | str/tuple | 与 v1 一致；`kind` 新增 `"archive"` |
| `flux_scale` ✅ | str | `"log10"`（唯一支持）；v1 缺省按 `"log10"` 处理并警告 |
| `flux_units` ✅ | str | `"erg/s/cm2/AA"` |
| `flux_kind` ✅ | str | `"surface"` / `"observed"` / `"normalized"` |
| `wavelength_units` ✅ | str | `"Angstrom"` |
| `wave_medium` ✅ | str | `"air"` / `"vacuum"` / `"mixed"` |
| `wave_sampling` | str | `"log"` / `"linear"` / `"custom"`（v1 已有） |
| `storage` | str | `"dense"`（v2 仅 dense） |
| `archive` / `archive_release` / `archive_revision` ✅ | str | 来源与版本 |
| `homepage` / `doi` / `license` / `citations` ✅ | str/JSON | 合规信息 |
| `selection` ✅ | JSON str | 构建选择 |
| `fixed_parameters` ✅ | JSON str | `{"alpha":0.0,"carbon":0.0,"vmicro":2.0}` |
| `abundance_scale` ✅ | str | 例如 BOSZ 的 `[M/H]` 说明 |
| `manifest_hash` / `grid_hash` ✅ | str | sha256 |
| `preprocessing_version` ✅ | str | 处理流程版本 |
| `n_nodes` / `n_valid` ✅ | int | 统计 |
| `creation_date` | ISO str | v1 已有 |

### 5.3 写入策略

- `dtype=float32`（log10 通量；精度足够，体积减半）；`wave` 保持 float64。
- 压缩：`compression="gzip", compression_opts=4, shuffle=True`。
- 分块：目标 chunk ≈ 1–4 MB。
  - 若 `nwave*4 <= 1 MB`：`chunks=(1,...,1,nwave)`（按节点整谱）；
  - 否则：`chunks=(1,...,1, min(nwave, 1MB//4))`，沿波长切。
  - 具体值在 Stage 1 用 BOSZ 1603×7500 做基准测试后固化。
- `grid_parameters` 中的字符串列用 h5py 变长字符串（`dtype=h5py.string_dtype()`）；写入前把 `None` 转 `""`。
- 原子写：先写 `<path>.tmp`，`flush` 后 `os.replace`；失败不留下半个文件。
- `to_hdf5(path, format_version=2)`：默认 2。`format_version=1` 只写 v1 已有字段，但**仍然修复** `grid_parameters` 丢失（这是 bug，不是格式差异）；新代码统一写 v2。

### 5.4 向后兼容与迁移

- v2 文件可被 v1 读取器读取（多余数据集/属性被忽略）。
- v1 文件可被 v2 读取器读取：缺失 `flux_scale` 时按 `"log10"`，缺失 `flux_units` 时按 `"erg/s/cm2/AA"`，并 `logger.warning` 一次。
- 不自动改写用户已有文件；提供 `ssm migrate <path>`（可选，Stage 2+）在原位补属性。
- `default_registry.json` 的 `format_version` 只增不改。

---

## 6. Python API 设计

### 6.1 主入口

```python
from stellarSpecModel import SpecGrid, SpecModel

grid = SpecGrid.from_archive(
    "bosz2024",
    teff=(3500, 8000),
    logg=(0.0, 5.0),
    metallicity=(-1.0, 0.5),      # 别名 → feh
    resolution="R500",
    alpha=0.0,                    # 固定维度
    carbon=0.0,
    microturbulence=2.0,
    wave_range=(3000, 10000),     # 可选；默认归档全范围
    resample=None,                # None = native；或 {"method":"log","step":1e-4}
    download=True,
    cache_dir=None,               # 默认 config.archive_PATH
    grid_dir=None,                # 默认 config.grid_PATH
    overwrite=False,
    allow_partial=True,           # 洞 → NaN
    progress=True,
)

model = SpecModel(grid)
flux = model.get_flux(teff=5700, logg=4.5, feh=0.0)
```

### 6.2 辅助 API

```python
SpecGrid.list_archives() -> list[ArchiveInfo]      # name, display, axes, resolutions, license
SpecGrid.describe_archive("bosz2024") -> ArchiveSpec
SpecGrid.from_archive(...) -> SpecGrid
SpecGrid.from_hdf5(path)                            # 不变
grid.to_hdf5(path, format_version=2)                # 扩展

SpecModel.get("bosz2024-r500-m0.00-a0.00-c0.00-v2-1a2b3c4d")
```

`GridFamily`（v2 预留）：

```python
family = SpecGrid.family_from_archive("bosz2024", alpha=(0.0, 0.2), ...)
family[0.0].get_flux(...)
```

### 6.3 参数别名与规范化

| 用户 kwarg | 规范名 | 说明 |
|---|---|---|
| `teff`, `Teff`, `T_eff` | `teff` | K |
| `logg`, `log_g` | `logg` | dex |
| `metallicity`, `m_h`, `fe_h`, `feh` | `feh` | dex；归档语义记录在 `abundance_scale` |
| `alpha`, `alpha_fe` | `alpha` | 固定维度 |
| `carbon`, `c_fe` | `carbon` | 固定维度 |
| `microturbulence`, `vturb`, `vmicro` | `vmicro` | 固定维度 |

- 未识别的 kwarg → `TypeError`（不要静默忽略）。
- 范围写法：`(lo, hi)` 闭区间；也接受 `lo, hi` 两个位置参数（Stage 2 可选）。
- 归档未覆盖的轴（例如 `bt-settl-cifist` 没有 α）→ 若用户显式传非默认值，`SelectionError` 并说明该归档的取值集合。

### 6.4 返回对象的 metadata

```python
grid.metadata == {
    "id": "bosz2024-r500-m-1.00_0.50-a0.00-c0.00-v2-1a2b3c4d",
    "kind": "archive",
    "format_version": 2,
    "archive": "bosz2024",
    "archive_release": "2024",
    "archive_revision": "2025-05-22T16:04:51Z",   # 或页面公告日期
    "homepage": "https://archive.stsci.edu/hlsp/bosz",
    "doi": "10.17909/T95G68",
    "license": "CC BY 4.0",
    "citations": ["Mészáros et al. 2024, A&A 688, A197", ...],
    "flux_scale": "log10",
    "flux_units": "erg/s/cm2/AA",
    "flux_kind": "surface",
    "wavelength_units": "Angstrom",
    "wave_medium": "mixed",
    "wave_sampling": "log",
    "abundance_scale": "[M/H] (all metals, solar-scaled)",
    "fixed_parameters": {"alpha": 0.0, "carbon": 0.0, "vmicro": 2.0},
    "selection": {...},
    "manifest_hash": "...",
    "grid_hash": "...",
    "preprocessing_version": "1",
    "n_nodes": 495, "n_valid": 431,
}
```

### 6.5 注册表集成

- 新增 `kind="archive"`（`MODEL_SCHEMA.choices` 追加），`registry.get_absolute_path` 走 `grid_PATH`。
- `SpecGrid.from_archive` 构建完成后：
  - 若 id 已存在且 `grid_hash` 一致 → 直接 `SpecModel.get(id)`；
  - 否则写入 `grid_PATH/<id>.h5`，`registry.add(...)`，`save()`。
- `refresh_status` 对 `archive` 与 `official` 一样：文件不在 → `missing`（不自动重下）。
- `Temporary` 标志：`from_archive(..., temporary=True)` 可标记为可清理。

### 6.6 与 `derive` 的关系

- `from_archive` 负责"从归档构建基础网格"；
- `derive` 负责"在已有网格上裁剪/重采样/派生"；
- 两者组合：先 `from_archive` 建基础网格，再 `derive` 做项目专用子集（可 alias）。
- 修复 `derive` 的 P2/P3/P9 后，两者共享同一套重采样与缓存语义。

### 6.7 异常

沿用 `excepts.py` 扩展：

```python
class ArchiveError(SpecModelError): ...
class UnknownArchiveError(ArchiveError): ...
class SelectionError(ArchiveError): ...
class OfflineError(ArchiveError): ...
class GridBuildError(ArchiveError): ...
```

---

## 7. CLI 设计

入口：`ssm`（`console_scripts`），实现于 `stellarSpecModel/cli.py`，`argparse`（不新增 click 依赖），重活全部懒加载。

```bash
# 1. 列出/描述归档
ssm archives
ssm archives --json
ssm describe bosz2024

# 2. 只做选择与清单，不下载
ssm plan bosz2024 --teff 3500:8000 --logg 0:5 --mh -1:0.5 \
    --resolution R500 --alpha 0 --carbon 0 --vmicro 2 --json

# 3. 下载（可断点续传）
ssm fetch bosz2024 --teff 3500:8000 --logg 0:5 --mh -1:0.5 \
    --resolution R500 --workers 8 --progress

# 4. 构建并注册网格
ssm build bosz2024 --teff 3500:8000 --logg 0:5 --mh -1:0.5 \
    --resolution R500 --out ~/.stellarSpecModel/grid_data/ \
    --wave-range 3000:10000 --resample log:1e-4 --register

# 5. 查看/加载
ssm list --kind archive
ssm info bosz2024-r500-m-1.00_0.50-a0.00-c0.00-v2-1a2b3c4d
ssm flux <id> --teff 5700 --logg 4.5 --feh 0.0 --out spectrum.txt

# 6. 派生
ssm derive <id> --select teff=4500:7000,logg=2:5 \
    --wave-range 4000:9000 --alias my-grid

# 7. 维护
ssm verify bosz2024 --all
ssm clean --archive-cache --dry-run
ssm citations bosz2024
```

约定：

- 参数范围统一 `lo:hi`（也接受 `lo..hi`）；
- `--dry-run` 打印将要下载的文件数/字节数；
- `--json` 机器可读输出；
- 退出码：0 成功，2 参数错误，3 选择为空，4 下载失败，5 构建失败；
- 所有命令支持 `--offline` 与 `--cache-dir`。

---

## 8. 测试方案

### 8.1 分层

| 层 | 内容 | 依赖网络 |
|---|---|---|
| 单元 | 文件名解析、selection 匹配、范围解析、URL 白名单、manifest 指纹、单位换算、`zero_policy`、轴推断 | 否 |
| 组件 | `HttpFetcher`（本地 HTTP server 模拟 206/404/500/超时/断点）、`CacheStore`、锁、原子写 | 否 |
| 预处理 | 重采样守恒、log10 往返、BOSZ H→F、PHOENIX BUNIT、SVO 头解析、洞→NaN | 否 |
| HDF5 | v1↔v2 往返、属性完整性、`grid_parameters` 持久化、压缩/分块、`from_hdf5(lazy=True)` | 否 |
| 回归 | 节点精确性（误差=0）、三线性中点、hole 异常、derive 子集/重采样一致性 | 否 |
| 兼容 | 旧 `MARCS_Model`/`BTCond_Model` 构造与 `get_flux` 不变；旧 HDF5 可读 | 否 |
| 集成（可选） | 每个归档取 1–3 个真实文件，构建 2×2×2 小网格 | **是** |

### 8.2 测试夹具（fixtures）

```
tests/
├── conftest.py
├── data/
│   ├── bosz_bulk_head.sh            # 前 50 行真实脚本片段
│   ├── bosz_r500_sample.txt.gz      # 1 个真实谱（CC BY 4.0，附 attribution）
│   ├── bosz_wave_r500_head.txt      # 前 100 个波长
│   ├── phoenix_wave_head.fits       # 2880 B header + 少量数据
│   ├── bt_settl_fid806_head.ascii   # 前 100 行 + 头
│   ├── ssap_bt_settl_head.xml       # 合成 VOTable（10 行）
│   ├── apogee_header.fits           # 2880 B 主头
│   └── v1_grid.h5 / v2_grid.h5      # 小体积合成网格
└── test_*.py
```

> 真实数据仅在 `tests/data/` 放**最小片段**并注明来源与许可；完整文件由 `SSM_TEST_DATA` 环境变量指向本地缓存，CI 默认跳过。

### 8.3 网络测试策略

- `@pytest.mark.network`，默认 `-m "not network"`；
- 每个归档 1 个"冒烟"测试：
  - BOSZ：下载 wave_r500 + 2 个谱（~90 KB），断言形状/列数/F=4πH；
  - PHOENIX：Range 读 1 个文件头（~60 KB），断言 `NAXIS1=1569128`、`BUNIT`；可选下载 6 MB 全文件；
  - BT-Settl：取 SSAP 清单（4.5 MB）+ 1 个 `fid` 的前 1 MB（Range），断言头字段；全文件测试标记 `network-slow`；
  - APOGEE：Range 读 FITS 头（~60 KB），断言 4 轴与 `CTYPE`；
  - POLLUX：**不测**（无自动化）。
- CI：`pytest -m "not network"` 必须全绿；夜间任务跑 `network`。

### 8.4 数值基准（golden）

| 测试 | 断言 |
|---|---|
| 节点精确性 | `get_flux` 在网格节点与 `10**flux_tensor[...]` 相对误差 < 1e-6（实测 0） |
| 重采样守恒 | `∫F dλ` 前后相对误差 < 1e-3（光学区间） |
| log 往返 | `log10 → 10**` 相对误差 < 1e-6 |
| BOSZ 单位 | `∫H dλ ≈ σT⁴/4π`（对 5000 K 样本，容差 2%） |
| 洞 | 缺失节点为 NaN；`get_flux` 落入洞内抛 `ValueError` |
| derive 一致性 | `derive(select)` 后节点值与父网格对应值完全相等 |
| HDF5 往返 | `to_hdf5` → `from_hdf5` 后 `wave/axes/flux/mask/grid_parameters` 全等 |
| 兼容 | 旧 `MARCS_Model` 在临时 HDF5 上的 `get_flux` 与基线一致 |

### 8.5 CI 与代码质量

- `pyproject.toml`：`pytest`、`ruff`、`mypy`（可选）；
- `pre-commit`：ruff format + check；
- 依赖分层：`[project.optional-dependencies] archive = ["requests>=2.28"]`，`test = ["pytest", "pytest-httpserver"]`；核心仍只依赖 numpy/scipy/h5py；
- 打包修复：`python_requires>=3.10`（代码已用 `X | None`），补全 `install_requires`。

---

## 9. 分阶段实施计划

> 工作量是**粗略人日**（1 人），不含科学验证与用户文档润色。

### Stage 0：地基（3–4 天，必须先行）

| 任务 | 产出 | 验收 |
|---|---|---|
| 测试骨架 | `tests/` + `pyproject.toml` + `pytest` 配置 | `pytest` 可离线全绿 |
| 修 P1 | `to_hdf5` 写 `grid_parameters` | 往返不丢数据 |
| 修 P2/P3 | `derive` 无波长操作可用；兼容/修正文档 | 两种写法都有测试 |
| 修 P6 | `SEDModel`/`BinarySEDModel` 默认 `specmodel=None` + 懒加载 | `import stellarSpecModel` 不联网/不建模型 |
| 修 P7/P8/P9 | scan `.hdf5`；`refresh_status` 不写盘或显式 save；缓存键含父 `grid_hash` | 单测 |
| HDF5 v2 写入/读取 | 5.2/5.3 的属性、压缩、分块、原子写、v1 兼容 | v1/v2 互读测试 |
| 格式语义 | `flux_scale/flux_units/flux_kind/wave_medium` 校验 | 缺失时默认 + 警告 |
| 注册表 | `kind="archive"`、`grid_PATH` 新目录、`default_registry` 清理 | 旧别名 `MARCS` 等仍可用 |

**Stage 0 不得改变**：`SpecGrid.__init__`、`get_flux` 的数学语义、旧 `StellarSpecModel` 子类行为、现有公开 import 路径。

### Stage 1：BOSZ 端到端 MVP（6–8 天）

| 任务 | 产出 |
|---|---|
| `archive/base.py`, `http.py`, `cache.py`, `manifest.py` | 基础设施 + 单测（本地 HTTP server） |
| `archive/bosz.py` | 清单解析、选择下推、`read()`（2 列/3 列、4πH、gzip） |
| `preprocess/` | 重采样、轴推断、洞、zero_policy、HDF5 写入 |
| `archive/api.py` + `SpecGrid.from_archive` | 端到端 |
| `cli.py` | `archives/describe/plan/fetch/build/list/info` |
| 集成测试 | 用户示例：1603 谱、~71 MB → 网格 |

**验收标准**：

1. `SpecGrid.from_archive("bosz2024", teff=(3500,8000), logg=(0,5), metallicity=(-1,0.5), resolution="R500")` 在干净缓存下可复现；
2. 中断后重跑只补缺失文件（断点续传）；
3. 删除 HDF5 后重跑，命中缓存，不重复下载；
4. 网格 `get_flux(teff=5700, logg=4.5, feh=0.0)` 与直接读取对应 BOSZ 文件在节点上一致（<1e-6）；
5. 洞节点 `get_flux` 抛异常；`allow_partial=False` 时构建失败并列出缺失组合；
6. `ssm build --dry-run` 能准确报告文件数与字节数；
7. 全程离线测试可跑。

### Stage 2：PHOENIX（Göttingen）（4–6 天）

- 适配器：共享 `WAVE_*.fits` + 逐模型 `-HiRes.fits`；目录索引 + 洞检测；`MedResFITS` zip 作为低带宽选项。
- 默认 `dln=1e-4` 重采样；`wave_range` 默认 3000–25000 Å（避免 1.57M 点全量）。
- 验收：选 20 个模型建 3×3×2 小网格；`BUNIT` 解析正确；体积与耗时报告。

### Stage 3：BT-Settl（SVO）（4–6 天）

- 适配器：SSAP `REQUEST=gettables` → `fid` 映射；`format=ascii` 解析；`bt-settl-cifist` 为默认，`bt-settl` 需显式并自动过滤 `teff<=7000`。
- 大文件策略：`Range` 预读头；可选 `--max-file-mb` 限制；默认只取参数子集。
- 验收：446 个 cifist 谱的清单可离线解析；取 5 个谱建 2×2×2 网格；引用/致谢自动写入 metadata。

### Stage 4：APOGEE MARCS（SDSS DR17）（5–8 天）

- 适配器：`dr17.sdss.org` + 镜像回退；目录索引；FITS 4D 立方读取（`astropy.io.fits` 的 `memmap`/分块），只取 `[M/H]` 子区间与指定 Teff/logg。
- 默认：`synspec/marcs/giantisotopes/sgGK_200921nlte/` 的一个 composition 文件 + 一个 class；`wave_range` 默认 15100–17000 Å。
- 验收：单个 0.5–0.8 GB 文件 → 11×8×15 子网格；内存峰值 < 2×文件大小的一个切片；断点续传可验证。

### Stage 5：POLLUX（1–2 天，暂缓自动下载）

- 只做 `PolluxManualAdapter`：用户提供网页导出的 `.spec` / `.fits` / `.vot` 目录，工具解析、建网格、写 provenance；
- 文档说明 robots/许可/引用；
- 若后续获得书面许可，再实现带 CSRF 的限速下载（独立 PR）。

### 依赖关系

```
Stage 0 ──► Stage 1 ──► Stage 2 ──► Stage 3 ──► Stage 4
                              └────► Stage 5 (manual, 可与 Stage 3 并行)
```

---

## 10. 风险与开放问题

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | BOSZ 2025-09-24 重算的实际生效时间不明 | 复现结果可能随上游变化 | 逐文件 `ETag/Last-Modified/sha256` 入库；`archive_revision` 可覆盖；提供 `--refresh` |
| R2 | BOSZ 8.5% 洞 + `mp/ms` 前缀随 logg 变 | 拼文件名会失败 | 只用官方 bulk 清单；NaN + mask |
| R3 | BOSZ 低分辨率零化 → `-inf` | 插值污染 | `zero_policy=truncate` 交集窗口；记录被裁区间 |
| R4 | PHOENIX 162 GiB / 无批量 | 带宽与磁盘 | 只取选择子集；`MedResFITS` 备选 |
| R5 | PHOENIX 许可不明确 | 再分发风险 | 不打包数据；只运行时下载；提示引用 |
| R6 | BT-Settl 单谱 12.8 MB / 无批量 | 构网格慢 | 默认 cifist + 小范围；并发限 2；支持 `--max-file-mb` |
| R7 | SVO 无服务端过滤 / 无 TAP | 清单 4.5 MB + 客户端过滤 | 缓存 `fid` 映射；一次清单多次复用 |
| R8 | APOGEE 单文件 0.5–0.8 GB / 59 TB | 磁盘与内存 | 子集 + `memmap` + Range；默认不整库 |
| R9 | `data.sdss.org` 在部分网络不可达 | 下载失败 | 默认 `dr17.sdss.org`，`data.sdss.org` 备选；可配置 |
| R10 | POLLUX robots 禁止 + VO 503 | 合规/可用性 | 不做自动下载；手工导入 |
| R11 | 轴名语义（`[M/H]` vs `[Fe/H]`） | 科学误用 | `abundance_scale` 显式记录；文档警示 |
| R12 | 通量类型混用（surface/observed/normalized） | 结果系统性偏差 | `flux_kind` 必填；`SED_model` 侧校验 |
| R13 | 内存峰值（derive/建网格） | OOM | 分块写；先裁剪再重采样；限制单次构建节点数 |
| R14 | 旧测试依赖联网/绘图 | CI 不可用 | 新测试默认离线；旧测试标记 `legacy` 不默认跑 |
| R15 | 包体积/依赖（pyphot/pytables） | 安装失败 | 可选依赖分层；核心惰加载 |

### 待确认问题（需要用户/作者输入）

1. BOSZ 的 2025 修复版本是否已经在 `archive.stsci.edu` 生效？是否需要固定到某一日期前的快照？
2. 默认网格是否允许"面通量 + 绝对通量"（与现有 MARCS/BTCond 一致），还是希望同时提供连续谱归一化版本？
3. PHOENIX/BT-Settl/SDSS 的再分发条款：是否接受"仅运行时下载、不随包分发"？
4. 是否需要"多 composition family"（α/C 变化）作为 v1 功能？还是先固定太阳丰度？
5. 默认波长范围：统一 3000–10000 Å，还是按归档原生全范围（BOSZ 到 32 µm）？
6. 是否需要与旧 `StellarSpecModel` 完全相同的 `get_flux(teff, feh, logg)` 位置参数风格，还是统一 keyword-only？

---

## 附录 A：可复现的官方入口与验证命令

> 以下命令均在 2026-11-20 实测通过（本机网络）。

### A.1 BOSZ 2024

```bash
# 官方入口与 DOI
curl -sI https://archive.stsci.edu/hlsp/bosz

# 目录
curl -s https://archive.stsci.edu/hlsps/bosz/bosz2024/ | grep -o 'href="[^"]*"'

# 波长为 R500 的公共网格
curl -sO https://archive.stsci.edu/hlsps/bosz/bosz2024/wavelength_grids/bosz2024_wave_r500.txt
wc -l bosz2024_wave_r500.txt        # 7500

# 单个 R500 谱（44,136 B）
curl -sO https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/\
bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz
gunzip -c bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz | head

# 官方 bulk 清单（10.8 MB，45,724 行 curl）
curl -sO https://archive.stsci.edu/hlsps/bosz/bosz2024/download_scripts/\
hlsp_bosz_bosz2024_sim_r500_m+0.00_v1_bulkdl.sh
grep -c '^curl' hlsp_bosz_bosz2024_sim_r500_m+0.00_v1_bulkdl.sh
```

### A.2 PHOENIX

```bash
# 说明页
curl -sI https://phoenix.astro.physik.uni-goettingen.de/

# 数据根
curl -s https://ftp.gwdg.de/pub/misc/phoenix/ | head

# 共享波长网格（12,556,800 B）
curl -sI https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/\
WAVE_PHOENIX-ACES-AGSS-COND-2011.fits

# 单个 HiRes 模型（6,287,040 B）
curl -sI https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/\
PHOENIX-ACES-AGSS-COND-2011/Z-0.0/lte03900-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits
```

### A.3 BT-Settl (SVO)

```bash
# 清单（4.5 MB VOTable，13,722 行）
curl -s 'https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=bt-settl' -o bt-settl.xml

# 单谱（12.8 MB ASCII；fid=806 = 3000/5/0/0）
curl -s 'https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=bt-settl&fid=806&format=ascii' \
  -o bt-settl-806.ascii
```

### A.4 APOGEE MARCS

```bash
# DR17 官方镜像（本机 data.sdss.org 超时）
curl -s https://dr17.sdss.org/sas/dr17/apogee/spectro/speclib/ | head

# 一个 class 目录（2,001 个 802 MB 文件）
curl -s https://dr17.sdss.org/sas/dr17/apogee/spectro/speclib/synth/synspec/marcs/\
solarisotopes/sdF_200921lte/ | grep -c '\.fits'

# 只读 FITS 头（57 KB）
curl -s -r 0-57599 -o head.fits https://dr17.sdss.org/sas/dr17/apogee/spectro/speclib/\
synth/synspec/marcs/solarisotopes/sdF_200921lte/am02cm02np00vp03.fits
```

### A.5 POLLUX

```bash
curl -sI https://pollux.oreme.org/
curl -s  https://pollux.oreme.org/robots.txt | grep -A1 'python-requests'
curl -s  https://pollux.oreme.org/vo/ssa?REQUEST=getCapabilities   # 503
```

---

## 附录 B：适配器伪代码

### B.1 BOSZ

```python
class BOSZ2024Adapter(ArchiveAdapter):
    spec = ArchiveSpec(
        name="bosz2024", display_name="BOSZ 2024 synthetic stellar spectra",
        homepage="https://archive.stsci.edu/hlsp/bosz",
        doi="10.17909/T95G68", license="CC BY 4.0",
        citations=("Mészáros et al. 2024, A&A 688, A197",
                   "Bohlin et al. 2017, AJ 153, 234"),
        axes={"teff": AxisSpec("teff", "K", "TEFF"),
              "logg": AxisSpec("logg", "dex", "LOGG"),
              "feh":  AxisSpec("feh", "dex", "M_H", ("metallicity",))},
        resolutions={f"R{r}": f"r{r}" for r in (500,1000,2000,5000,10000,20000,50000)}
                  | {"rorig": "rorig"},
        flux_kind="surface", wave_medium="mixed", supports_partial=True,
    )

    def discover(self, sel, cache):
        res = self._res_dir(sel.resolution)          # "r500"
        metal_dirs = self._metal_dirs(sel.ranges["feh"])
        files = []
        for m in metal_dirs:
            script = cache.get_or_fetch(self._bulk_url(res, m))
            for rel, url in parse_bulk_script(script):
                p = parse_bosz_name(rel)
                if p and matches(p, sel):
                    files.append(RemoteFile(key=rel, url=url, size=None,
                                            params=p.params, attrs=p.attrs,
                                            resolution=res))
        return Manifest(...)

    def read(self, remote, path):
        wave = self._wave_grid(remote.resolution)    # 缓存的 7500 点
        cols = np.loadtxt(gzip.open(path))           # (7500, 2)
        flux = 4*np.pi*cols[:,0]                     # F = 4πH
        yield RawSpectrum(wave=wave, flux=flux, continuum=cols[:,1],
                          wave_medium="mixed", flux_kind="surface",
                          params=..., source=...)
```

### B.2 PHOENIX

```python
class PhoenixAdapter(ArchiveAdapter):
    def discover(self, sel, cache):
        listing = cache.get_or_fetch(self.root)      # Apache autoindex
        files = []
        for sub in listing:
            for name in sub.files:
                p = parse_phoenix_name(name)         # teff/logg/feh/alpha
                if p and matches(p, sel):
                    files.append(RemoteFile(key=..., url=..., params=p.params))
        return Manifest(...)

    def read(self, remote, path):
        flux = fits.getdata(path, 0)                 # float32 (1,569,128)
        wave = fits.getdata(self.wave_path, 0)       # 缓存
        yield RawSpectrum(wave=wave, flux=flux, continuum=None,
                          wave_medium="vacuum", flux_kind="surface", ...)
```

### B.3 BT-Settl

```python
class BTSettlAdapter(ArchiveAdapter):
    def discover(self, sel, cache):
        xml = cache.get_or_fetch(self.ssap_url(sel.model))   # 4.5 MB
        table = parse_votable(xml)                            # (teff, logg, meta, alpha, fid)
        rows = [r for r in table if matches(r, sel)]
        return Manifest(files=[RemoteFile(key=str(r.fid),
                         url=f"{base}?model={model}&fid={r.fid}&format=ascii",
                         params=..., attrs={"model": model}, ...) for r in rows])

    def read(self, remote, path):
        wave, flux = parse_svo_ascii(path)           # 跳过 # 头
        yield RawSpectrum(wave=wave, flux=flux, continuum=None,
                          wave_medium="air", flux_kind="surface", ...)
```

### B.4 APOGEE

```python
class ApogeeAdapter(ArchiveAdapter):
    def read(self, remote, path):
        with fits.open(path, memmap=True) as hdul:
            data = hdul[0].data                       # (15, 8, 11, 38001) = (M_H, logg, Teff, wave)
            hdr = hdul[0].header
            wave = hdr["CRVAL1"] + np.arange(hdr["NAXIS1"]) * hdr["CDELT1"]
            for i_m, i_g, i_t in np.ndindex(data.shape[:3]):
                # 只取 remote.params 指定的 M_H 子区间与 Teff/logg 范围
                yield RawSpectrum(wave=wave, flux=data[i_m, i_g, i_t], ...)
```

---

## 附录 C：约束对照表（与本任务"重要约束"逐条对应）

| 约束 | 本方案如何满足 |
|---|---|
| 不破坏现有 `SpecGrid`/`SpecModel` | 只增不改；`get_flux` 数学语义不变；旧测试保留 |
| 保持公开 API 向后兼容 | `MARCS_Model()` 等签名不变；`SpecGrid(...)`/`from_hdf5`/`to_hdf5` 兼容；新入口是新增 classmethod |
| 不重复实现插值 | 复用 `RegularGridInterpolator` 与 `pyrebin`；预处理只做数据转换 |
| 核心插值模块不引入网络 | `SpecGrid.py`/`specmodel.py` 顶层不 import `requests`；`from_archive` 函数内懒加载；CI 断言 |
| 不默认整库下载 | 必须显式给范围；默认 R500/太阳丰度；`--dry-run` 报告体积；有 `max_files/max_bytes` 保护 |
| 不假设格式/参数定义相同 | 每个归档独立 `ArchiveSpec`/`read()`；`abundance_scale`/`flux_kind`/`wave_medium` 显式记录 |
| 可维护/可测试/可扩展 | 适配器 + 预处理 + 基础设施分层；离线单测；新增归档只需实现 3 个方法 |
| 设计阶段不改代码 | v0.1 设计阶段未改动 `stellarSpecModel/` 与 `test/`；v0.2 的实现改动限定在新增 `archive/`、`preprocess/`、`cli.py` 与必要的兼容性修复 |

---

## 附录 D：执行摘要（给 reviewer 的 10 行版）

1. 现有 `SpecGrid` 是合适的统一容器；插值代码无需改动。
2. 必须先补 HDF5 语义（flux_scale/units/kind/wave_medium）和 4 个 bug（`grid_parameters` 丢失、`derive` wave=None、import 期下载、registry 扫描）。
3. 下载层新增 `archive/` 包：Adapter + HttpFetcher + Cache + Manifest。
4. 预处理层新增 `preprocess/`：单位还原 → 重采样（复用 pyrebin）→ 轴并集/NaN → HDF5 v2。
5. BOSZ 用官方 bulk `.sh` 当清单，避免洞与 `mp/ms` 前缀问题。
6. 用户示例在 R500 下约 1603 谱 / 71 MB，可端到端打通。
7. PHOENIX 走 Göttingen/GWDG，不走 SVO；162 GiB 需子集。
8. BT-Settl 走 SVO SSAP 两步法，默认 `bt-settl-cifist`（446 谱）。
9. APOGEE 只做子集（一个 0.5–0.8 GB 立方 = 1,320 谱）。
10. POLLUX 暂不自动抓取（robots 禁止、VO 503），先做手工导入。
