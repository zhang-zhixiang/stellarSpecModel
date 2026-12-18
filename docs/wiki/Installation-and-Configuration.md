# 安装、配置与命令补全

## 1. 环境要求与安装

- **Python 版本**：`>= 3.10`
- **核心依赖**（随包自动安装）：`numpy`、`scipy`、`astropy`、`h5py`、`tqdm`、`requests`
- **可选依赖**（仅在使用旧 SED / 测光模块时需要）：`matplotlib`、`pyphot`、`extinction`

### 从源码安装

```bash
git clone https://github.com/zhang-zhixiang/stellarSpecModel.git
cd stellarSpecModel

# 核心安装（推荐：光谱下载、网格构建、SpecModel 插值与 MCMC 拟合）
pip install -e .

# 如需同时使用 SED / 测光绘图模块：
pip install -e ".[sed]"

# 开发与测试依赖：
pip install -e ".[test]"
```

安装完成后，终端会自动注册命令行入口 `ssm`：

```bash
ssm --help
```

> **轻量化导入设计**：`import stellarSpecModel` 和 `from stellarSpecModel import SpecModel, SpecGrid` **不会**触发导入 `matplotlib`、`pyphot`、`extinction` 或 `requests`，在无头计算节点上启动极快。

---

## 2. 默认目录结构与环境变量

所有本地数据默认存放在 `~/.stellarSpecModel/` 下，并可通过环境变量覆盖（适合高性能计算集群将大文件放到高速共享盘或大容量 scratch 盘）：

| 环境变量 | 默认路径 | 用途 |
|---|---|---|
| `stellarSpecModel_grid_PATH` | `~/.stellarSpecModel/grid_data/` | 存放正式 `.h5` 网格文件（`ssm build` 默认输出目录、`ssm register --copy` 目标目录） |
| `stellarSpecModel_cache_PATH` | `~/.stellarSpecModel/cache/` | 存放 `SpecModel.derive()` 自动生成的派生子网格缓存 `.h5` |
| `stellarSpecModel_download_PATH` | `~/.stellarSpecModel/download/` | `ssm download` 省略目录时的默认下载根目录（按 `<source>/<resolution>/` 隔离） |
| `stellarSpecModel_user_registry` | `~/.stellarSpecModel/user_registry.json` | 用户模型注册表 JSON 文件 |
| `stellarSpecModel_grid_build_max_bytes` | `2147483648` (2 GiB) | `GridBuilder` 内存构建软上限 |

### 在集群 / 服务器上自定义数据目录示例

将以下内容写入 `~/.bashrc` 或 `~/.zshrc`：

```bash
export stellarSpecModel_grid_PATH="/data/share/stellar_grids/grid_data/"
export stellarSpecModel_cache_PATH="/scratch/$USER/ssm_cache/"
export stellarSpecModel_download_PATH="/scratch/$USER/ssm_download/"
```

### 只读 `$HOME` 环境说明

在部分计算节点上 `$HOME` 为只读文件系统：
- 只读查询操作（如 `ssm list`、`SpecModel.list_models()`、`SpecModel.load(path)`）不会强制写入 `user_registry.json`；
- 如果需要派生子网格，请通过 `derive(..., cache_dir="/tmp/ssm_cache")` 或设置 `stellarSpecModel_cache_PATH` 指定可写目录。

---

## 3. 启用 `ssm` 终端 Tab 键补全

`ssm` 内置零外部依赖的 Bash / Zsh 补全脚本生成器，可补全子命令、所有 `--参数` 选项、数据源名称（`phoenix`、`bosz2024`、`bosz2017`、`allende2018`）、常见分辨率档位以及本地文件路径。

### Bash

```bash
# 当前终端临时生效
eval "$(ssm completion bash)"

# 永久生效（写入 ~/.bashrc）
echo 'eval "$(ssm completion bash)"' >> ~/.bashrc
source ~/.bashrc
```

### Zsh（macOS 默认 Shell）

```bash
# 当前终端临时生效
eval "$(ssm completion zsh)"

# 永久生效（写入 ~/.zshrc）
echo 'eval "$(ssm completion zsh)"' >> ~/.zshrc
source ~/.zshrc
```

> 若 Zsh 提示 `compdef: command not found`，请在 `~/.zshrc` 中该行之前加上 `autoload -Uz compinit && compinit`。
