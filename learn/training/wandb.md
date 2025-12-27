# wandb 使用笔记

## 1. 登录

第一次在本地使用 `wandb` 时，需要登陆并输入自己的 API key：

```bash
wandb login --relogin eddd2b35059ac20b3a99e1224372374a1fb0336f
```

执行后会提示 “Successfully logged in”。如果在 Notebook 里看到 `wandb.login()` 的输入弹窗，也填入这一串即可。

## 2. 最小示例

```python
import time
import numpy as np
import wandb

wandb.init(project="demo", name="loss-curve", config={"lr": 2e-4, "batch_size": 32})

for step in range(1, 201):
    loss = np.exp(-step / 40) + 0.05 * np.random.randn()
    wandb.log({"train/loss": loss}, step=step)
    time.sleep(0.01)

wandb.finish()
```

运行后登录你的 W&B 仪表板即可看到名为 `train/loss` 的曲线。

## 3. 与训练脚本集成

在 `scripts/pretrain.py` 里保持默认配置（`trackers = ("jsonl", "wandb")`）即可自动开启 `WeightsBiasesTracker`。训练过程中会记录：

- `Finetune/Loss`、`Finetune/Loss (Raw)`、`Finetune/Step Time`；
- `Finetune/Learning Rate`；
- 以及你手动追加的其他指标（通过 `metrics.commit()`）。

只要 `wandb login` 过一次，后续训练命令都会自动把指标同步到指定 project。
