不是的，如果你是想**复现这篇 Prismatic VLMs 论文里的主模型（PRISM 系列）**，正常应该是：

> **直接用 single-stage 训练，一步走完，不再单独跑 align 阶段。**
> 也就是说：**不用先跑 558k 对齐阶段，再跑 665k finetune。**

---

## 论文本身是怎么说的？

在第 4.1 节里，他们专门做了一个实验：

* 对比： 

  **两阶段（multi-stage）**：
  1️⃣ 用 558k caption（llava-laion-cc-sbu-558k）只训练 projector（align 阶段）
  2️⃣ 再用 665k instruct 数据训练 projector + LM（finetune 阶段）

  **单阶段（single-stage）**：
  直接训练 projector + LM，不再单独预训练 projector

结论：

* **single-stage 性能不比 two-stage 差，反而略好**
* 而且：
  * 省掉了 20–25% 训练算力
  * **“同时也不再需要那批只给 projector 用的 caption 子数据（558k 那一份）”**

因此他们后面的所有实验 + 最终的 PRISM 模型，都采用：

> **单阶段训练：冻结视觉 backbone，只训练 projector + LM，一次性在完整数据混合上训练两轮。**

---

## 那我现在跑代码，应该怎么选？

可以按你的目标区分：

### 1. 目标：复现论文里的 **PRISM 模型 / main results**

* 按论文推荐：
  * ✅ **用 single-stage 配置**
  * ✅ 冻结 visual backbone
  * ✅ 用 llava-v1.5-instruct + LRV-Instruct / LVIS-Instruct-4V 等混合数据
  * ❌ **不必单独跑 558k align 阶段**
* 也就是说，`llava-laion-cc-sbu-558k` 在这种设置下是 **“可选 / 不用”** 的，Dataset Registry 里列着它，更多是为了兼容：
  * 复现原版 LLaVA v1.5
  * 或者做 multi-stage 的 ablation 实验

### 2. 目标：严格“复刻原版 LLaVA v1.5 训练流程”

如果你想做的是：

> 完全复现 LLaVA v1.5 官方两阶段训练，而不是复现 PRISM

那才是：

1. 先用 **llava-laion-cc-sbu-558k** 做 align（只训练 projector）
2. 再用 **llava-v1.5-instruct 665k** 做 finetune（训练 projector + LM）

这一步是为了和原论文做 **apple-to-apple reproduce**，Prismatic 只是拿这个做 baseline，然后才提出 single-stage 更好。

---

## 帮你一句话拍板

> 如果你的目标是**复现 Prismatic 这篇论文自己的模型**：
> 👉 **直接用 single-stage 训练，不需要先跑 align 阶段，也可以不用 558k 那份 caption-only 数据。**

---

## 可以顺便记一下的英文表达

* **single-stage training**：单阶段训练
* **two-stage training pipeline**：两阶段训练流程
* **skip the alignment stage**：跳过对齐阶段
* **directly fine-tune the VLM on the full data mixture**：直接在完整数据混合上微调 VLM

比如你跟朋友说：

> 我在复现 Prismatic，那套模型其实不需要再跑 LLaVA 那种两阶段流程了，I just use **single-stage training and skip the alignment stage**, 直接在 instruct 数据（再加一些额外数据）上把 projector 和 LM 一起训两轮就行。
>
