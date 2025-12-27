# Qwen3 适配修复报告（中文）

## 报错原因概述
- **模型初始化崩溃**：Qwen3 的 `config` 里 `parallel_attn` 为 `null/None`，`transformers` 在 `post_init` 会拿它去跟 `ALL_PARALLEL_STYLES` 迭代校验，若 `parallel_attn` 为 `None` 或 `ALL_PARALLEL_STYLES` 为空/None，就会抛 `TypeError` 或 “Unsupported tensor parallel style colwise”。
- **不支持的入参**：Qwen3 的 `from_pretrained` 不接受 `do_sample/temperature/top_p` 这些生成参数，传入会报 `unexpected keyword argument`。
- **数据集处理报错**：Qwen3 加载出的分词器类是 `Qwen2TokenizerFast`，原来只处理了 `LlamaTokenizerFast` 和 `CodeGenTokenizerFast`，导致数据加载时报 “Tokenizer ... is not explicitly handled”。

## 修改说明

### `prismatic/models/backbones/llm/qwen3.py`
1) **手动加载并修正 config，绕过 parallel_attn/ALL_PARALLEL_STYLES 的坑**
   - **原来**：直接调用父类 `HFCausalLLMBackbone.__init__`，未对 Qwen3 的特殊 config 做处理。
   - **现在**：自己加载 config，并做以下处理：
     - 强制 `config.parallel_attn = []`，避免 `null` 导致 post_init 迭代报错。
     - 如果 `transformers.modeling_utils.ALL_PARALLEL_STYLES` 为 `None`，补成 `["colwise", "rowwise"]`，让默认的 `colwise` 校验能通过。
     - 用修正后的 config 构建模型；加载 tokenizer 并确保 `padding_side="right"`。
2) **移除不被 Qwen3 接受的生成参数**
   - **原来**：`from_pretrained` 里传了 `do_sample/temperature/top_p`，Qwen3 构造不支持。
   - **现在**：只传 config 和 `use_flash_attention_2`。
3) **补充必要 import**
   - 新增 `AutoTokenizer`、`modeling_utils` 以支撑上述手动加载与补丁逻辑。

### `prismatic/preprocessing/datasets/datasets.py`
1) **识别并兼容 Qwen3 的分词器类型**
   - **原来**：只判断 `LlamaTokenizerFast` 和 `CodeGenTokenizerFast`，遇到 Qwen3 的 `Qwen2TokenizerFast` 直接报错。
   - **现在**：引入 `Qwen2TokenizerFast`，并与 `LlamaTokenizerFast` 相同处理（必要时 `rstrip` 结尾空格），防止数据管线报错。
   - **对应报错**：`ValueError: Tokenizer of type '<class 'transformers.models.qwen2.tokenization_qwen2_fast.Qwen2TokenizerFast'>' is not explicitly handled!`

## 结论
这些修改解决了：
- Qwen3 初始化因 `parallel_attn`/`ALL_PARALLEL_STYLES` 导致的 TypeError/不支持并行样式报错。
- Qwen3 构造函数不接受生成参数的报错。
- 数据加载阶段未识别 Qwen3 tokenizer 类型的报错。

文件位置：`learn/fix_qwen3.md`
