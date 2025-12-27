# 实验说明：Prism-DINOSigLIP 最优模型预训练

## 目标模型

- 论文中表现最强的一组是 Prism-DINOSigLIP（7B/13B），融合 DINOv2 + SigLIP 视觉表征、Llama-2 Base 语言模型，并使用单阶段 2 个 epoch 训练。
- 配置均在 `prismatic/conf/models.py` 的 `prism-dinosiglip+7b/13b` dataclass 中，`arch_specifier="no-align+fused-gelu-mlp"`，需搭配 `--dataset.type llava-lvis4v-lrv`。

## 数据准备

1. **LLaVA v1.5 Instruct & Alignment**

   ```bash
   python scripts/preprocess.py --dataset_id "llava-v1.5-instruct" --root_dir .
   python scripts/preprocess.py --dataset_id "llava-laion-cc-sbu-558k" --root_dir .
   ```

   生成 `download/llava-v1.5-instruct/llava_v1_5_mix665k.json` 与 `download/llava-laion-cc-sbu-558k/chat.json`。
2. **LVIS-Instruct-4V**（增强空间与定位）

   ```bash
   cd download/llava-v1.5-instruct/coco
   wget http://images.cocodataset.org/zips/val2017.zip && unzip val2017.zip && rm val2017.zip
   cd -
   python scripts/additional-datasets/lvis_instruct_4v.py
   ```

   生成 `llava_v1_5_lvis4v_mix888k.json`。
3. **LRV-Instruct**（图表/科学图多样性）

   ```bash
   cd download/llava-v1.5-instruct/lrv
   gdown https://drive.google.com/uc?id=1k9MNV-ImEV9BYEOeLEIb4uGEUZjd3QbM
   tar -xvf image.tar.gz && mv image lrv-vg && rm image.tar.gz
   gdown https://drive.google.com/uc?id=1Dey-undzW2Nl21CYLFSkP_Y4RrfRJkYd
   unzip chart_image.zip && mv chart_image lrv-chart && rm chart_image.zip
   gdown https://drive.google.com/uc?id=1pWkxE2kqpys1VdwBi99ZXN6-XY5SqhwU   # filter_cap1.json
   gdown https://drive.google.com/uc?id=1NTxkuRPlvDn7aWaJpK_yb0p5r0cxPLNZ  # filter_cap_more1.json
   gdown https://drive.google.com/uc?id=13j2U-ectsYGR92r6J5hPdhT8T5ezItHF  # chart_release_update.json
   cd -
   python scripts/additional-datasets/lrv_instruct.py
   ```

   输出 `llava_v1_5_lrv_mix1008k.json` 与 `llava_v1_5_lvis4v_lrv_mix1231k.json`。

> 在仓库根目录执行命令时，将 `--dataset.dataset_root_dir .` 即可与上述路径保持一致。

## 硬件与耗时

- 官方实验在 AWS p4de.24xlarge（8×A100 80GB）上进行。
- Prism 7B 单阶段 2 epochs 用时 <9 小时；13B 规模约需 15–18 小时（同硬件、相同全局 batch=128）。
- 需启用 PyTorch FSDP + BF16 混合精度，GPU 显存至少 80GB；若 GPU 数减少，需降低 per-device batch 并使用梯度累积。

## 训练命令示例

```bash
export HF_TOKEN=$(cat .hf_token)   # Llama-2 访问令牌

torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/pretrain.py \
  --stage finetune \
  --model.type "prism-dinosiglip+13b" \
  --dataset.type "llava-lvis4v-lrv" \
  --dataset.dataset_root_dir . \
  --run_root_dir runs \
  --hf_token "$HF_TOKEN"
```

- `--stage finetune` 表示单阶段训练（配置中已禁用 projector-only 阶段）。
- 默认全局 batch=128、AdamW(2e-5)、warmup+cosine、2 epochs，与论文附录一致。
- 若需自定义模型名或输出目录，可附加 `--model.model_id my-prism-13b`、`--run_id <tag>`。

7B 版本完全共用同一数据与硬件设置，只需把 `--model.type` 改为 `prism-dinosiglip+7b`（全局 batch 128、两轮 epoch 不变）：

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 2 scripts/pretrain.py \
  --stage finetune \
  --model.type "prism-dinosiglip+7b" \
  --dataset.type "llava-lvis4v-lrv" \
  --dataset.dataset_root_dir . \
  --run_root_dir runs \
  --hf_token "$HF_TOKEN"
```

## 其他注意事项

- 所有数据集为开放许可；模型继承 Llama-2 许可，需遵守 Llama Community License。
- 训练前确保 Flash-Attention 2 安装完成，运行 `ninja --version`、`pip install flash-attn --no-build-isolation`。
- 评估端可参考我们的公共评测仓库 `https://github.com/TRI-ML/vlm-evaluation`，内含 12 个基准的统一脚本。
