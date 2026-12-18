# 跨机迁移与网格注册

在实际科研工作中，最常见的高效流程是：**在网络通畅的服务器 A 上下载并构建好 HDF5 网格文件（如 `phoenix_R10000.h5`），再通过 `scp` / `rsync` 直接复制到集群或本机 B 上注册使用**。

`stellarSpecModel` 的 HDF5 v2 文件是**完全自描述（self-contained）**的——所有物理单位、波长基准、参数轴范围、固定参数和 `grid_hash` 指纹全部内嵌在 `.h5` 文件本身中，跨机复制无需携带 SQLite 队列或 `user_registry.json`。

---

## 1. 三种注册方式（CLI）

### 方式一：放入默认网格目录后一键扫描（最省心）

```bash
# 把 .h5 文件复制到默认目录 ~/.stellarSpecModel/grid_data/
cp phoenix_R10000.h5 ~/.stellarSpecModel/grid_data/

# 扫描默认目录并自动解析注册所有合法的 SpecGrid HDF5 文件
ssm register --scan
```

### 方式二：原地注册任意路径的文件或目录（不复制文件）

适合文件存放在公共存储盘（如 `/data/share/grids/`），不希望再拷贝一份占用磁盘的场景：

```bash
# 注册单个文件（默认使用 HDF5 内部 id，否则用文件名）
ssm register /data/share/grids/phoenix_R10000.h5

# 注册时自定义模型别名/ID
ssm register /data/share/grids/phoenix_R10000.h5 --model-id phoenix_mrs

# 扫描并注册整个外部目录（自动跳过非 SpecGrid 的普通 .h5 文件）
ssm register /data/share/grids/
```

### 方式三：注册并原子复制到默认网格目录

```bash
ssm register /tmp/phoenix_R10000.h5 --copy
# 如已存在同名模型需要覆盖更新：
ssm register /tmp/phoenix_R10000.h5 --copy --overwrite
```

---

## 2. 查看已注册模型与元数据

```bash
# 列出注册表中所有模型（只读操作，不会修改磁盘上的 user_registry.json）
ssm list
ssm list --kind archive

# 查看某个模型的全部科学元数据、网格维度与波长点数
ssm info phoenix_R10000
ssm info phoenix_R10000 --json
```

---

## 3. 在 Python 中操作 `ModelRegistry`

```python
from stellarSpecModel import registry, SpecModel

reg = registry.get_registry()

# 原地注册单个 HDF5
record = reg.register_h5("/data/grids/phoenix_R10000.h5", overwrite=True)
print(record["id"], record["metadata"]["wave_frame"], record["metadata"]["flux_units"])

# 或者扫描默认目录
registered_ids = reg.scan_default_dirs()

# 添加短别名（逻辑软链接，不复制文件）
reg.add_alias("phoenix", "phoenix_R10000")
reg.save()

# 之后就可以直接用短名加载
model = SpecModel.get("phoenix", lazy=False)
```

---

## 4. HDF5 v2 文件结构与元数据规范

每个由 `build_grid()` / `SpecGrid.to_hdf5()` 生成的 HDF5 v2 文件都包含以下结构：

```text
phoenix_R10000.h5
├── wave                        # 1D float64 波长数组 (Angstrom)
├── flux_tensor                 # (n_0, ..., n_k, n_wave) float32 gzip 压缩 log10(flux)
├── valid_mask                  # (n_0, ..., n_k) bool 有效网格点掩码（False 表示物理空洞）
├── axes/
│   ├── teff                    # 1D float64 严格递增轴节点
│   ├── logg
│   └── feh
├── grid_parameters/            # 每个网格节点对应的物理参数数组
└── attrs (根属性):
    ├── format_version = 2
    ├── axis_names = ['teff', 'logg', 'feh']
    ├── id = 'phoenix_R10000'
    ├── source = 'phoenix'
    ├── resolution = 'R10000'
    ├── flux_scale = 'log10'
    ├── flux_units = 'erg/s/cm2/AA'
    ├── wavelength_units = 'Angstrom'
    ├── wave_frame = 'vacuum'           # 'vacuum' | 'air' | 'mixed'
    ├── wave_air_threshold_aa = 2000.0  # mixed 网格的空气/真空切换阈值
    ├── wave_sampling = 'log'           # 'log' | 'linear' | 'custom'
    ├── wave_range = [3000.0, 25000.0]
    ├── axes_range = {'teff': [...], 'logg': [...], 'feh': [...]}
    ├── fixed_parameters = {'alpha': 0.0}
    ├── n_nodes, n_valid
    └── grid_hash = '<sha256>'          # 用于 derive() 父网格指纹校验
```

> **原子写盘保证**：`to_hdf5()`、`ModelRegistry.save()`、`register_h5(..., copy_to_grid_dir=True)` 全部采用 `.tmp` + `os.replace()` 原子替换，避免进程中断留下损坏的半成品文件。
