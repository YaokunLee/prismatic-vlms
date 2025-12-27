## 问题背景

在 RunPod 上的虚拟环境 `/workspace/env/prismatic-vlms` 使用 `uv venv` 创建。`uv` 会把 Python 解释器安装到默认的 `/root/.local/share/uv/python/`，但 `/root` 并不是挂载的网络卷，pod 重启后该目录即被清空，导致虚拟环境内的 `python`/`pip` 软链接指向不存在的可执行文件。

> 备注：即便虚拟环境已经创建，`bin/python` 和 `bin/pip` 依然依赖 `~/.local/share/uv/python/...` 中的真实解释器；因此只要 `uv` 默认的安装目录被清空，虚拟环境就会立刻失效，无法执行任何 Python 命令或安装包。

## 现象

- 进入虚拟环境后运行 `pip install numpy<2` 报错 `cannot execute: required file not found`。
- 检查 `/workspace/env/prismatic-vlms/bin/python` 发现它链接到 `/root/.local/share/uv/python/.../python3.10`，但该路径不存在。
- 即使 `uv python install 3.10` 手动执行一次恢复可用，下一次 pod 重启还是会丢失，需要重新安装，影响效率。

## 修改方案

1. **持久化 Python 安装路径**：在 `setup_uv_path.sh` 中创建 `/workspace/uv/python` 目录，并把 `UV_PYTHON_INSTALL_DIR` 设置为该路径，使 `uv python install` 下载的解释器保存在网络卷内。
2. **修正 PATH 与环境变量**：脚本会清除 `.bashrc` 里旧的 `/workspace/uv/bin` 配置，追加 `export PATH="/workspace/uv:$PATH"` 与 `export UV_PYTHON_INSTALL_DIR="/workspace/uv/python"`，保证每个 session 都能直接运行 `uv`，并让后续创建/更新虚拟环境时默认使用持久化解释器。
3. **自动拉取 Python**：若 `/workspace/uv/python` 中缺少 3.10 版本，脚本会调用 `/workspace/uv/uv python install 3.10` 自动下载安装（该目录在网络卷中，重启后仍然存在）。
4. **重建虚拟环境**：删除旧的 `/workspace/env/prismatic-vlms`，在新的环境变量下重新运行 `uv venv --python 3.10 ...`，再通过 `python -m ensurepip` 装好 pip 并安装依赖（例如 `numpy<2`），确保 `pyvenv.cfg` 指向持久化的解释器。

通过以上修改，即使 pod 重新启动，Python 解释器仍保留在 `/workspace/uv/python` 中，虚拟环境无需重新安装解释器即可直接使用 `pip`/`python`。

> 说明：`UV_PYTHON_INSTALL_DIR` 一旦指向 `/workspace/uv/python`，后续执行的任何 `uv python install` 或 `uv venv --python ...` 都会自动复用该目录，新的虚拟环境也会引用持久化的解释器，避免再次依赖 `/root/.local/share/uv`。

## 与 Conda 的取舍

Conda 在创建环境时会把 Python 解释器和所有已安装包复制到目标环境前缀（通常是 `~/miniconda3/envs/...`），所以只要把 Conda 根目录/环境前缀放在 `/workspace` 这样的持久卷里，重启后所有环境都能正常工作。不再需要像 `uv` 那样额外设置 `UV_PYTHON_INSTALL_DIR`。

代价是每个 Conda 环境占用的磁盘空间更大，激活/切换环境时也会花更久的时间去读取元数据、设置大量环境变量（例如 `PATH`、`LD_LIBRARY_PATH` 等）。`uv`/`venv` 结构更轻量，激活速度快，但必须保证所依赖的 Python 解释器路径始终存在。

进一步说明：

- Conda 环境是完整的前缀目录，含 Python 和全部依赖，每个包在每个环境里都复制一份，体积较大。
- Conda 需要维护自身的 `repodata.json`、索引和硬链接信息，激活时也要设置许多变量，因此切换/激活环境会比 `venv`/`uv venv` 慢。
- `uv`/`venv` 只是引用已有的解释器，激活过程主要是更新 `PATH` 等少量变量，速度快且轻量；但若解释器路径被删除（如默认放在 `/root/.local/share/uv`），虚拟环境就会失效。

### 工具对比一览


| 工具                    | 是否自带 Python 安装器                      | 虚拟环境是否依赖单独解释器目录     | 激活/切换速度 | 典型优点                                  | 典型缺点                                                      |
| ----------------------- | ------------------------------------------- | ---------------------------------- | ------------- | ----------------------------------------- | ------------------------------------------------------------- |
| `uv`                    | 是（`uv python install`）                   | 是，默认`~/.local/share/uv/python` | 很快          | 轻量、单文件部署、创建/激活速度快         | 解释器默认不持久，需要自定义`UV_PYTHON_INSTALL_DIR`           |
| `venv`/`python -m venv` | 否，依赖系统已有 Python                     | 否（与`python` 可执行紧耦合）      | 很快          | Python 内置、配置简单                     | 无法下载新版本 Python，必须系统已有对应版本                   |
| Conda                   | 是（`conda install`/`conda create` 会拉取） | 否，每个环境自带解释器和包         | 较慢          | 依赖完全隔离、管理工具成熟、兼容性好      | 环境体积大、激活/切换慢，占用更多磁盘                         |
| Pyenv + venv            | 是（`pyenv install`）                       | 否（venv 指向 pyenv 安装的解释器） | 中等          | 能方便安装多版本 Python，再配合 venv 轻量 | 需要额外配置`pyenv`、`pyenv-virtualenv`，在容器内使用可能受限 |

> 选择建议：若希望完全自动管理解释器且部署轻量，可继续使用 `uv` 并将 `UV_PYTHON_INSTALL_DIR` 指向 `/workspace/uv/python`；若更喜欢传统工作流且磁盘充足，可考虑 Conda；若只需系统已有 Python，可直接用 `venv` 即可。

在 pod 上还是使用 Conda 吧
