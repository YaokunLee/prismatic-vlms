# [](https://)FSDP + Activation Checkpointing 常见问题解析

## 0. 把模块设为 checkpointed 有什么意义？Transformers 为什么要这么做？

“激活（activation）”指前向传播过程中产生的中间张量，反向传播时需要它们来计算梯度。大模型里单个 Transformer block 的激活往往占用大量显存；如果直接保存所有激活，很快就会 OOM。把模块包成 checkpointed 的好处是：

- **节省显存**：前向阶段不再缓存该模块的激活，反向时重新执行一次 forward 来得到同样的中间量。显存峰值降低，换来的代价是多一次计算时间。
- **使更大 batch / 更深模型可训练**：当显存瓶颈被激活占据时，checkpoint 能释放空间给更大的 batch size，或让 13B/34B 等模型在单机多卡上可行。

Transformers 默认在 `gradient_checkpointing_enable()` 里启用这一行为，目的是让用户在不开启 FSDP 的情况下也能用较小显存训练 LLaMa、T5 等模型（尤其是在 FP32 或更长上下文时）。代码里会自动禁用缓存、标记需要 checkpoint 的层，并在 forward 中调用 `torch.utils.checkpoint.checkpoint`，以最小改动获得这些好处。

## 1. `model.gradient_checkpointing_enable()` 做了什么？

在 Hugging Face Transformers 里，这个方法会遍历模型（通常是 `PreTrainedModel`），把 `GradientCheckpointingMixin` 支持的模块（如 `LlamaDecoderLayer`）设置成 checkpointed。具体动作是：

- 将 `use_cache=False`，避免缓存 KV（否则梯度检查点会被后向重算破坏）；
- 给每个 transformer block 打上 `gradient_checkpointing = True` 标记，forward 时用 `torch.utils.checkpoint.checkpoint` 包裹核心计算；
- 这样做的结果是前向传播不再保存所有激活，而是在反向传播时重新执行一遍这些层，节省 GPU 显存但增加了一次额外计算。

## 2. 为什么 FSDP 会破坏这个行为？

FSDP（Fully Sharded Data Parallel）会把每个子模块的参数在多个 GPU 之间切片并在 forward/backward 前后自动 gather/scatter。HF 默认的 checkpoint 实现假设“整个模块的参数常驻于当前 GPU”。在 FSDP 下：

- 某些层在 forward 内部才会 all-gather 参数，如果 checkpoint 在重算时被调度到另一个 GPU rank，就可能找不到必要的参数；
- HF 的实现通常使用 *reentrant* checkpoint（`torch.utils.checkpoint` 默认）。FSDP 的自动通信 overlap 会和 reentrant backward 嵌套导致死锁或重复 all-gather，官方文档因此建议改用 `checkpoint_wrapper(..., checkpoint_impl=CheckpointImpl.NO_REENTRANT)` 这类可控策略。
  所以需要自己“标记哪些层应当 checkpoint + 用 FSDP 兼容的 wrapper”。

## 3. `checkpoint_wrapper` 有什么用？

PyTorch 2.x 引入了 `torch.distributed.algorithms._checkpoint.checkpoint_wrapper`，它能把任意 `nn.Module` 包装成 checkpointed 版本，同时允许指定实现细节（reentrant 或 no-reentrant）。示例：

```python
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper, CheckpointImpl

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)
        )

    def forward(self, x):
        return x + self.ffn(x)

block = Block()
ckpt_block = checkpoint_wrapper(block, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
```

`ckpt_block` 的 forward 会自动应用 gradient checkpointing（即前向扔掉激活、后向重算），同时保持与 FSDP 等分布式特性兼容。FSDP 版本的 `apply_activation_checkpointing` 就是批量对满足条件的子模块调用这个 wrapper。

## 4. `CheckpointImpl.NO_REENTRANT` 是什么？还有别的选项？

`CheckpointImpl` 目前常见三个值：

- `REENTRANT`：兼容 PyTorch 1.x 行为，调用 `torch.utils.checkpoint.checkpoint`（reentrant autograd）。
- `NO_REENTRANT`：使用新的非重入实现，避免在后向图里嵌套 autograd 函数，更适合和 FSDP/NVLink 通信交错使用；官方推荐在多 GPU/高并发下用这个，减少死锁风险。
- `NO_CHECKPOINT`：等价于不做 checkpoint（占位用）。
  FSDP 官方示例基本都选 `NO_REENTRANT`，因为它不会堆叠额外的 autograd context，通信调度更加稳定。

## 5. “避免与通信 overlap 冲突” 是什么意思？

FSDP 会在前向/反向阶段自动触发 AllGather/ReduceScatter，把参数或梯度与通信 overlap 来提高吞吐。当 checkpoint 是 reentrant 时，PyTorch 会在 backward 里重新进入同一个 forward 函数，导致通信和计算的触发顺序与第一次 forward 不一致，甚至在部分 rank 尚未完成 gather 时再次触发 gather，引起死锁或重复拷贝。使用 `NO_REENTRANT` 的 wrapper 能保证 checkpoint 的重算是一个普通模块调用，通信顺序与原 forward 一致，从而“更容易与 FSDP 通信的 overlap 逻辑兼容”。

## 6. `apply_activation_checkpointing` 做什么？为什么能省显存？

这是 PyTorch FSDP 提供的助手函数，它会遍历模型，对满足 `check_fn` 的子模块调用上面的 `checkpoint_wrapper_fn`。在我们的代码里：

```python
non_reentrant_wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
apply_activation_checkpointing(
    self.vlm,
    checkpoint_wrapper_fn=non_reentrant_wrapper,
    check_fn=lambda m: isinstance(m, self.llm_transformer_layer_cls)
)
```

意思是：把每个 LLM Transformer 层替换成“forward 不存激活、backward 时重算”的版本。省显存的原因是：大模型里激活（中间张量）往往比参数还占内存，把它们扔掉后再重算能显著降低内存峰值，代价是反向传播时多了一次前向计算。对 7B/13B LLM 这类场景尤其重要。

## 7. `dist.barrier()` 是干什么的？为什么能同步进程？

`torch.distributed.barrier()` 会让当前进程阻塞，直到同一个进程组里的所有 rank 都调用到 barrier。内部实现通常是对同一个 `ProcessGroup` 执行一次 AllReduce/AllGather，因此只有当所有 GPU 都执行到该语句时才会继续。这样可以确保“所有 rank 都已完成前面的参数分片 / checkpoint 包装操作”再进入下一阶段，避免某些 rank 先一步运行导致找不到模块或通信对象。
