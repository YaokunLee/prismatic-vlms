# Prismatic VLMs

[![arXiv](https://img.shields.io/badge/arXiv-2402.07865-df2a2a.svg?style=for-the-badge)](https://arxiv.org/abs/2402.07865)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.1-EE4C2C.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/get-started/locally/)
[![Python](https://img.shields.io/badge/python-3.10-blue?style=for-the-badge)](https://www.python.org)
[![License](https://img.shields.io/github/license/TRI-ML/prismatic-vlms?style=for-the-badge)](../LICENSE)

[**安装**](#安装-installation) | [**用法**](#用法-usage) | [**预训练模型**](#预训练模型-pretrained-models) | [**训练-vlm**](#训练-vlms-training-vlms)

这是一个灵活且高效的视觉语言模型（VLM）训练代码库，核心特点如下：

- **多样的视觉特征 Backbone**：原生支持 [CLIP](https://arxiv.org/abs/2103.00020)、[SigLIP](https://arxiv.org/abs/2303.15343)、[DINOv2](https://arxiv.org/abs/2304.07193) 等骨干网络，甚至可以融合不同骨干。通过 [TIMM](https://huggingface.co/timm) 十分容易添加新的视觉模型。
- **基础版与指令微调 LLM**：借助 [Transformers](https://github.com/huggingface/transformers) 的 `AutoModelForCausalLM`，支持任意基础版或指令版语言模型，并内置合适的提示词处理。如需新增你喜欢的 LLM，欢迎发起 PR。
- **便捷的扩展能力**：利用 PyTorch FSDP 与 Flash-Attention，可在不同数据配比上高效训练 10 亿到 340 亿参数规模的模型。

若你对系统化评估 VLM 感兴趣，欢迎查看我们的[评测代码库](https://github.com/TRI-ML/vlm-evaluation)，它通过自动化测试框架整合了 12 个成熟的视觉语言基准。

---

## 安装 (Installation)

代码基于 Python 3.10 开发，但兼容 Python >= 3.8。需要 PyTorch 2.1 或以上版本，官方安装指南见[此处](https://pytorch.org/get-started/locally/)。我们验证过的组合包括：
- [2024/02/16] PyTorch 2.1.0、Torchvision 0.16.0、Transformers 4.34.1、Flash-Attention 2.3.3。
- [2024/03/24] PyTorch 2.2.1、Torchvision 0.17.0、Transformers 4.38.1、Flash-Attention 2.5.5。

安装好 PyTorch 后，可在本地以可编辑模式安装本项目（或直接用 `pip install git+https://github.com/TRI-ML/prismatic-vlms`）：

```bash
git clone https://github.com/TRI-ML/prismatic-vlms
cd prismatic-vlms
pip install -e .

# 训练阶段还需要 Flash-Attention 2（https://github.com/Dao-AILab/flash-attention）
pip install packaging ninja

# 验证 Ninja => 正常情况下应返回退出码 0
ninja --version; echo $?

# 安装 Flash Attention 2
#   =>> 如遇构建问题，可先执行 `pip cache remove flash_attn`
pip install flash-attn --no-build-isolation
```

若安装过程中遇到问题，请提交 GitHub Issue。

## 用法 (Usage)

安装完成后，加载并推理预训练 `prismatic` 模型非常简单：

```python
import requests
import torch

from PIL import Image
from pathlib import Path

from prismatic import load

# 对于 Llama-2 等受限模型，需要先申请访问权限并获取访问令牌
hf_token = Path(".hf_token").read_text().strip()
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# 加载预训练 VLM（可传本地路径或 HF Hub ID）
model_id = "prism-dinosiglip+7b"
vlm = load(model_id, hf_token=hf_token)
vlm.to(device, dtype=torch.bfloat16)

# 下载一张图片并准备提示词
image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png"
image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")
user_prompt = "What is going on in this image?"

# 构建提示词
prompt_builder = vlm.get_prompt_builder()
prompt_builder.add_turn(role="human", message=user_prompt)
prompt_text = prompt_builder.get_prompt()

# 生成文本!
generated_text = vlm.generate(
    image,
    prompt_text,
    do_sample=True,
    temperature=0.4,
    max_new_tokens=512,
    min_length=1,
)
```

如果想通过终端 CLI 与模型交互，请查看 [scripts/generate.py](../scripts/generate.py)。

## 预训练模型 (Pretrained Models)

我们发布了工作中训练的 **全部 49 个** VLM，覆盖不同视觉表示、语言模型、数据以及模型规模。完整清单（含结构化描述）收录在 [`prismatic/models/registry.py](../prismatic/models/registry.py)，后续新模型也会同步到此处。

我们还提供顶层 API，可按论文图表中的命名实例化模型，或根据描述浏览所有预训练模型：

```python
from prismatic import available_model_ids_and_names, available_model_ids, get_model_description
from pprint import pprint

# 列出所有 HF Hub ID
a = available_model_ids()
pprint(a)

# 列出 HF Hub ID 与论文中的易读名称
pprint(available_model_ids_and_names())

# 打印并返回指定模型（按名称或 ID）的描述
#   =>> 详细 schema 请参阅 `prismatic/models/registry.py`
description = get_model_description("Prism-DINOSigLIP 13B (Controlled)")
```

当前表现最好的模型是 `Prism-DINOSigLIP` 系列，尤其在空间理解与定位任务上表现突出。

---
**关于模型许可与商业用途的说明**：本仓库代码采用 MIT 许可，但预训练模型会继承训练数据集与底层 LLM 的许可约束。

**[2024/02/09]** 目前的 VLM 皆以 Llama-2 为基础，因此遵循 [Llama Community License](https://ai.meta.com/llama/license/)，该许可允许商业用途。模型还使用了 LLaVa 指令微调数据。

**[2024/05/05]** 基于 Mistral 与 Phi-2 的新模型分别遵循对应的 Apache 与 MIT 许可。

随着新模型推出，我们会在 README 及各模型的 LICENSE 文件中同步更新。如有疑问欢迎提交 Issue。

## 训练 VLMs (Training VLMs)

除了提供所有预训练模型，我们也开源了完整的训练指引与配置，方便你复现所有结果（甚至包括训练过程中 batch 顺序）。

#### 预训练数据集
我们使用 [LLaVa v1.5 Instruct 数据集](https://github.com/haotian-liu/LLaVA/blob/main/docs/Data.md)。可运行 [`scripts/preprocess.py`](../scripts/preprocess.py) 自动下载：

```bash
# 下载 llava-v1.5-instruct（指令微调）图像与文本数据，并包含必要的后处理
python scripts/preprocess.py --dataset_id "llava-v1.5-instruct" --root_dir <PATH-TO-DATA-ROOT>

# 如果还需显式的视觉-语言对齐数据
python scripts/preprocess.py --dataset_id "llava-laion-cc-sbu-558k" --root_dir <PATH-TO-DATA-ROOT>
```

我们还会混合使用 [LVIS-Instruct-4V](https://arxiv.org/abs/2311.07574) 与 [LRV-Instruct](https://arxiv.org/abs/2306.14565) 等数据集。下载脚本与说明位于 [`scripts/additional-datasets`](../scripts/additional-datasets)。欢迎提交 PR 扩展新的数据集。

#### 模型配置与训练脚本

训练入口是 [`scripts/pretrain.py`](../scripts/pretrain.py)。我们通过 [`draccus`](https://pypi.org/project/draccus/0.6/) 提供模块化、基于 dataclass 的配置接口；全部 42 个配置可在 [`prismatic/conf/models.py`](../prismatic/conf/models.py) 中找到。

训练使用 PyTorch 的 Fully Sharded Data Parallel（FSDP）以在多 GPU 上分布式训练；对于较小模型或调试，还提供简单的 DDP 实现。可使用 `torchrun` 启动预训练任务。

下面给出一个示例：在单机 8 卡环境下，使用 Vicuña-v1.5 7B + DINOv2 与 SigLIP 融合的视觉 Backbone，并以 letterbox padding 处理非正方图像：

```bash
# 在仓库根目录运行
torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/pretrain.py \
  --model.type "one-stage+7b" \
  --model.model_id "<NAME OF NEW MODEL>" \
  --model.vision_backbone_id "dinosiglip-vit-so-384px" \
  --model.image_resize_strategy "letterbox" \
  --model.llm_backbone_id "vicuna-v15-7b"
```

请注意，`model.type` 用于指定要继承的基础配置；所有可用取值可在 [config 文件](../prismatic/conf/models.py) 中对应 dataclass 的 `model_id` 字段里查看。

---

## 仓库结构 (Repository Structure)

项目结构概览：

+ `prismatic` - Python 包源码，包含模型加载、训练、数据预处理等核心功能。
+ `scripts/` - 预处理、训练与推理脚本。
+ `LICENSE` - MIT 许可，欢迎尽情折腾！
+ `Makefile` - 顶层 Makefile，目前包含 lint 检查与自动修复，可按需扩展。
+ `pyproject.toml` - 项目的完整配置（依赖与工具设置）。
+ `README.md` - 正文档（本文件为中文版）。

---

#### 引用 (Citation)

如果本代码或模型对你的研究工作有所帮助，请引用我们的[论文](https://arxiv.org/abs/2402.07865)：

```bibtex
@inproceedings{karamcheti2024prismatic,
  title = {Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models},
  author = {Siddharth Karamcheti and Suraj Nair and Ashwin Balakrishna and Percy Liang and Thomas Kollar and Dorsa Sadigh},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2024},
}
```
