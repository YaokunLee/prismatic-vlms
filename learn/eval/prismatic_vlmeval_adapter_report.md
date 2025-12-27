# Prismatic × VLMEvalKit 适配记录

## 目标

在不修改全局环境的前提下，用 VLMEvalKit 评测自研 Prismatic 模型（GQA/VQAv2/RefCOCO 等），并避免 LAVIS/VLMEvalKit 降级现有的 `transformers` / `timm`。

## 目录位置

- 适配器：`eval/VLMEvalKit/prismatic_vlmeval_adapter.py`
- 启动包装：`eval/VLMEvalKit/run_prismatic_vlmeval.py`
- 报告：`learn/eval/prismatic_vlmeval_adapter_report.md`（本文）

## 关键改动与原因

1. **自定义 BaseModel 适配器**（`prismatic_vlmeval_adapter.py`）

   - 直接继承 `vlmeval.vlm.base.BaseModel`，实现 VLMEvalKit 要求的核心接口 `generate_inner`。
   - 使用 `message_to_promptimg` 处理单图输入，保持与 VLMEvalKit 默认多模态消息格式兼容。
   - 加载 Prismatic vision/LLM backbone + prompt builder，使用 `generate_batch` 输出答案。
   - 这样不用改动 VLMEvalKit 源码，只增加一个轻量类，便于后续维护。
2. **注册包装脚本**（`run_prismatic_vlmeval.py`）

   - 运行时把适配类注册到 `vlmeval.vlm` 和 `supported_VLM`，模型名设为 `prismatic-custom`。
   - 通过环境变量传入 checkpoint/model_id/backbone/device 等，减少硬编码，方便复用。
   - 在仓库根和 `eval/VLMEvalKit` 提前注入 `PYTHONPATH`，无需改安装的 site-packages。
   - 这样做的原因：VLMEvalKit 默认只在自身 `vlm/api` 模块找类，包装脚本能无侵入接入自定义模型。
3. **环境隔离建议**

   - 新建 venv 安装 `pip install -e .`（prismatic）保持 `transformers==4.52.0/timm==0.9.10` 不变。
   - 安装 VLMEvalKit 用 `--no-deps`，缺啥再补，防止它修改 transformers/timm。

## 使用步骤（云端示例）

```bash
cd /workspace/projects/prismatic-vlms
python -m venv .venv-vlmeval
source .venv-vlmeval/bin/activate
pip install --upgrade pip

# 安装 prismatic（带固定 transformers/timm）
pip install -e .

# 安装 VLMEvalKit（源码，避免自动依赖）
pip install "git+https://github.com/open-compass/VLMEvalKit.git"
# 如提示缺包再补：decord ftfy iopath fairscale opencv-python-headless pycocotools pillow pandas openpyxl tqdm

# 运行 GQA 示例，可替换数据集名（VQAv2/TextVQA/RefCOCOg 等）
PYTHONPATH=$PWD:$PWD/eval/VLMEvalKit \
PRISMATIC_CHECKPOINT=/workspace/projects/prismatic-vlms/runs/prism-qwen3-dinosiglip+4b+stage-finetune+x7/checkpoints/latest-checkpoint.pt \
PRISMATIC_MODEL_ID=prism-qwen3-dinosiglip+4b \
PRISMATIC_VISION_BACKBONE_ID=dinosiglip-vit-so-224px \
PRISMATIC_LLM_BACKBONE_ID=qwen3-4b-base \
python eval/VLMEvalKit/run_prismatic_vlmeval.py \
  --data GQA \
  --model prismatic-custom \
  --work-dir outputs/vlmeval/prismatic \
  --mode all \
  --reuse
```

可选环境变量：

- `PRISMATIC_DEVICE`（默认 `cuda`，可设 `cpu`）
- `PRISMATIC_MAX_NEW_TOKENS`（默认 32）
- `PRISMATIC_DO_SAMPLE`（`true/false`，默认 false）
- `PRISMATIC_TEMPERATURE`（默认 0.7）
- `PRISMATIC_ARCH_SPECIFIER`（默认 `gelu-mlp`）
- `PRISMATIC_IMAGE_RESIZE`（默认 `resize-crop`）

## 为什么不用直接改 VLMEvalKit 源码

- 官方 `run.py` 只认识 `vlmeval.vlm` 内的类。用包装脚本临时注册，避免 fork/改动三方库，升级 VLMEvalKit 时不受影响。
- 保持主环境安全，不让它自动安装/降级 transformers/timm。

## 后续可选项

- 如需多 GPU/分布式：设置 `CUDA_VISIBLE_DEVICES` 或用 `torchrun`（遵循 VLMEvalKit README）。
- 长文本/思维链：可设 `PRED_FORMAT=tsv` 防止 xlsx 截断；`SPLIT_THINK=True` 让其解析 `<think>...</think>`。
- 若改模型路径/backbone，只需改环境变量或包装脚本里的默认值。

## 备选方案：原生 VLMEvalKit CLI（推荐）

- 已在 `eval/VLMEvalKit/sitecustomize.py` 注册 `prismatic-custom`，带默认 checkpoint/backbone 配置。
- 运行时只需把该目录放到 `PYTHONPATH`，然后直接用 VLMEvalKit 自带 CLI：

```bash
PYTHONPATH=$PWD/eval/VLMEvalKit:$PYTHONPATH \
python -m vlmeval.run \
  --data GQA \
  --model prismatic-custom \
  --work-dir outputs/vlmeval/prismatic \
  --mode all \
  --api-nproc 4
# 如需重新跑推理，去掉 --reuse 或设成 false；其他参数按 VLMEvalKit README 调整。
```

- 如需改 checkpoint/backbone，可编辑 `eval/VLMEvalKit/sitecustomize.py` 里的 `DEFAULTS`。
