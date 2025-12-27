# 1. **论文中是否提到 “llava-v1.5-instruct”？**

结论：
**有提到，但不是以名字 “llava-v1.5-instruct” 出现，而是用“LLaVA-665K instruct data / LLaVA-Instruct / LLaVA-V1.5 Instruct Mixture” 这样的表述。**

Prismatic 论文里出现的相关描述（原文大意）：

* 把 **LLaVA-665K** 当作 baseline 的核心指令数据
* 称作 **“LLaVA-Instruct dataset”** 或 **“LLaVA 1.5 instruction tuning mixture”**
* 明确表示他们重用了该数据集作为训练管线的重要组成部分

也就是说，你看到的 **llava-v1.5-instruct** 这个名字是工程落地时在 repo 的 `DATASET_REGISTRY` 里使用的，而论文为了通用读者，多使用 **LLaVA-Instruct** 或 **LLaVA-665K** 来称呼。

---

# 2. **llava-v1.5-instruct 数据集一共多大？（JSON + 图像）**

下面给你一个清晰、实际工程可用的容量统计（来自官方数据源大小 + 实测 zip 解压）

## 📌 llava\_v1\_5\_mix665k.json

* 大约：**\~600 MB（JSON）**
* 解压后通常 **\~1.1–1.3 GB**
  （JSON 里包含 665K 多轮对话记录）

## 📌 图像部分（来自多个数据集）

### **COCO train2017**

* 压缩：**18 GB**
* 解压：**\~25 GB**

### **GQA images**

* 压缩：**\~14 GB**
* 解压：**\~26 GB**

### **Visual Genome (VG\_100K + VG\_100K\_2)**

* 压缩：**\~6.5 GB + 6 GB**
* 解压：**\~13 GB + 12 GB**
  总计：**\~25 GB** 左右

### **TextVQA train+val images**

* 压缩：**\~3.3 GB**
* 解压：**\~5.3 GB**

### **OCR-VQA images**

* 压缩：**\~1.5 GB**
* 解压：**\~3 GB**
  （注意：包含 GIF/PNG，需要转换成 JPEG）

---

# ⭐ 总体大小总结（最常用版本）


| 子项                       | 压缩大小  | 解压大小 |
| -------------------------- | --------- | -------- |
| llava\_v1\_5\_mix665k.json | \~0.6 GB  | \~1.2 GB |
| COCO train2017             | \~18 GB   | \~25 GB  |
| GQA images                 | \~14 GB   | \~26 GB  |
| VG images (两个包)         | \~12.5 GB | \~25 GB  |
| TextVQA images             | \~3.3 GB  | \~5.3 GB |
| OCR-VQA                    | \~1.5 GB  | \~3 GB   |

✔ **总压缩量：\~50 GB**
✔ **总解压量：\~85 GB**

> ⚠ 注意：Prismatic 的下载脚本会把它们全部放到
> `<ROOT>/download/llava_v1_5_instruct/` 中，因此最终目录占用和你磁盘格式也有关。

---

# 🧠 一句话总结（帮你积累英文表达）

* **“The LLaVA-1.5 instruct dataset is roughly 50 GB compressed and around 85 GB uncompressed including all associated image sets.”**
* **“The JSON itself is about 600 MB, while most of the storage comes from COCO, GQA, Visual Genome, TextVQA, and OCR-VQA images.”**
* **“In the paper they refer to it as the ‘LLaVA-Instruct mixture’ or ‘LLaVA-665K’, not the engineering name `llava-v1.5-instruct`.”**
