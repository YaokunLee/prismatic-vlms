# qwen3_prompter.py

from typing import Optional

from prismatic.models.backbones.llm.prompting.base_prompter import PromptBuilder

# 你可以复用和 LLaMa2 一样的 system prompt，
# 或者单独给 Qwen3 定义一套，这里给一个默认的。
SYS_PROMPTS_QWEN3 = {
    "prismatic": (
        "You are a helpful language and vision assistant. "
        "You are able to understand the visual content that the user provides, "
        "and assist the user with a variety of tasks using natural language."
    ),
}


class Qwen3ChatPromptBuilder(PromptBuilder):
    """
    PromptBuilder for Qwen3 Instruct models (e.g., Qwen/Qwen3-4B-Instruct-2507).

    - 输入 role 仍然是 "human" / "gpt"（和现有 FinetuneDataset 一致）
    - 内部映射为 ChatML 风格的:
        human    -> <|im_start|>user ... <|im_end|>
        gpt      -> <|im_start|>assistant ... <|im_end|>
        system   -> <|im_start|>system ... <|im_end|>  (在第一轮 human 之前插入一次)
    - 不处理 tools / <think>，只做纯文本对话格式化。
    """

    def __init__(self, model_family: str, system_prompt: Optional[str] = None) -> None:
        super().__init__(model_family, system_prompt)

        # 选择 system prompt：优先用传入的；否则用默认表；再否则置为 None
        if system_prompt is None:
            self.system_prompt = SYS_PROMPTS_QWEN3.get(self.model_family, None)
        else:
            self.system_prompt = system_prompt

        self.bos, self.eos = "", ""

        # 累积构造的 prompt + 当前轮数
        self.prompt: str = ""
        self.turn_count: int = 0

    # ====== 内部包装函数 ======

    def _wrap_system(self, msg: str) -> str:
        msg = msg.strip()
        return f"<|im_start|>system\n{msg}<|im_end|>\n"

    def _wrap_user(self, msg: str) -> str:
        # 和其他 PromptBuilder 一致，先去掉 <image> 占位
        msg = msg.replace("<image>", "").strip()
        return f"<|im_start|>user\n{msg}<|im_end|>\n"

    def _wrap_assistant(self, msg: str) -> str:
        msg = msg.replace("<image>", "").strip()
        # 训练阶段我们也给 assistant 加 <|im_end|>
        return f"<|im_start|>assistant\n{msg}<|im_end|>\n"

    # ====== PromptBuilder 接口实现 ======

    def add_turn(self, role: str, message: str) -> str:
        """
        按你现有的约定：
        - 偶数轮 (turn_count % 2 == 0):  role 必须是 "human"
        - 奇数轮:                         role 必须是 "gpt"
        """
        if (self.turn_count % 2) == 0:
            assert role == "human", f"Expected role `human` at turn {self.turn_count}, got `{role}`"
        else:
            assert role == "gpt", f"Expected role `gpt` at turn {self.turn_count}, got `{role}`"

        wrapped = ""

        # 第一轮 human 之前，如果有 system_prompt，则先插入一条 system 消息
        if self.turn_count == 0 and self.system_prompt is not None:
            wrapped += self._wrap_system(self.system_prompt)

        if (self.turn_count % 2) == 0:
            # human -> user
            wrapped += self._wrap_user(message)
        else:
            # gpt -> assistant
            wrapped += self._wrap_assistant(message)

        # 累积到整体 prompt 里
        self.prompt += wrapped
        self.turn_count += 1

        # 返回本轮真正 append 的字符串，供 Dataset 单独 tokenize
        return wrapped

    def get_potential_prompt(self, message: str) -> str:
        """
        用于“如果下一轮 human 说了这句话，prompt 会长什么样”。
        FinetuneDataset 里你不一定用得到，但保持接口一致。
        """
        prompt_copy = str(self.prompt)

        # 如果当前还没有任何轮次，且有 system_prompt，先加 system
        if self.turn_count == 0 and self.system_prompt is not None:
            prompt_copy += self._wrap_system(self.system_prompt)

        # 再加一条“假想的” user 消息
        prompt_copy += self._wrap_user(message)

        return prompt_copy.rstrip()

    def get_prompt(self) -> str:
        """
        返回当前完整 prompt 字符串（有时推理 / debug 会用到）。
        """
        return self.prompt.rstrip()
