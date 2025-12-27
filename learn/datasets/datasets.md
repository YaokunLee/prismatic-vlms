# ，Dataset Registry Overview

本文档汇总 `prismatic/preprocessing/download.py` 中 `DATASET_REGISTRY` 列出的数据集及其组成，帮助你在下载/整理数据时了解每个条目包含的内容与来源。

## llava-laion-cc-sbu-558k

- **用途**：对应 LLaVA v1.5 训练流程中的 *align* 阶段（模型学习从图像直接生成 caption）。
- **数据来源**：由 BLIP 采样的 558K 图文对（来自 LAION、Conceptual Captions、SBU 等语料），并转换成 “human ↔ gpt” 对话格式。
- **包含文件**：
  - `chat.json` *(blip_laion_cc_sbu_558k.json)*：主文件，记录 558k 条指令-回复对，格式如 `{"human": prompt, "gpt": caption}`。
  - `images/` *(images.zip)*：与上述 JSON 匹配的 JPEG 图像，已经过 LLaVA 预处理（224×224）。

## llava-v1.5-instruct

- **用途**：LLaVA v1.5 的 *finetune* 阶段（视觉对话/指令微调）。我们也用它来训练 Prism 系列模型。
- **数据来源**：665K 条多轮对话，融合 COCO/GQA/OCR-VQA/TextVQA/Visual Genome 等多种图像；每个子数据集需要对应的原始图像集。
- **包含文件**：
  - `llava_v1_5_mix665k.json`：主对话文件，包含 665K 条 “<image> + instruction” → “assistant 回复” 的记录。
  - `coco/train2017/` *(train2017.zip)*：COCO 2017 训练集图像，覆盖大部分指令样本。
  - `gqa/images/` *(GQA images.zip)*：GQA 数据集图像（偏关系/推理问题）。
  - `ocr_vqa/images/` *(ocr_vqa.zip)*：OCR-VQA 切片（下载后需将 GIF/PNG 转成 JPG，用 `convert_to_jpg`）。
  - `textvqa/train_images/` *(train_val_images.zip)*：TextVQA 图像；用于含文字识别的指令。
  - `vg/VG_100K/` 与 `vg/VG_100K_2/` *(Visual Genome images.zip + images2.zip)*：Visual Genome 两个分块，涵盖多实体、多关系场景。

> 下载脚本会将所有文件放到 `<ROOT>/download/<dataset_id>/`。对于需要解压的条目（`extract: True`），脚本会自动处理 `.zip` 并按 `name` 重命名。
