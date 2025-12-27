"""
llama2.py

Class definition for all LLMs derived from LlamaForCausalLM.
"""

from typing import Optional, Type

import torch
from torch import nn as nn
from transformers import AutoTokenizer, Qwen3ForCausalLM, modeling_utils
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

from prismatic.models.backbones.llm.base_llm import HFCausalLLMBackbone, LLMBackbone
from prismatic.models.backbones.llm.prompting import (
    LLaMa2ChatPromptBuilder,
    PromptBuilder,
    PurePromptBuilder,
    VicunaV15ChatPromptBuilder,
)
from prismatic.models.backbones.llm.prompting import Qwen3ChatPromptBuilder

QWEN3_MODELS = {
    # 只有 pre-training
    # prismatic paper 表明 base 模型效果应该是最好的，因为指令微调会破坏 base 模型学到的结构，instruct 模型会学很多
    # 多模态大模型不需要的结构
    "qwen3-4b-base": {
        "llm_family": "qwen3", "llm_cls": Qwen3ForCausalLM, "hf_hub_path": "Qwen/Qwen3-4B-Base"
    },
    # qwen3-4b 做了 post-training
    "qwen3-4b": {
        "llm_family": "qwen3", "llm_cls": Qwen3ForCausalLM, "hf_hub_path": "Qwen/Qwen3-4B"
    },
    # qwen3-4b-instruct 做了指令微调
    "qwen3-4b-instruct": {
        "llm_family": "qwen3", "llm_cls": Qwen3ForCausalLM, "hf_hub_path": "Qwen/Qwen3-4B-Instruct-2507"
    },
    "qwen3-8b-base": {
        "llm_family": "qwen3", "llm_cls": Qwen3ForCausalLM, "hf_hub_path": "Qwen/Qwen3-8B-Base"
    },

    "qwen3-4b-awq": {
        "llm_family": "qwen3", "llm_cls": Qwen3ForCausalLM, "hf_hub_path": "Qwen/Qwen3-4B-AWQ"
    }

}


# Registry =>> Support LLaMa-2 Models (from HF Transformers)
# fmt: off
# fmt: on

class Qwen3LLMBackbone(HFCausalLLMBackbone):
    def __init__(
            self,
            llm_backbone_id: str,
            llm_max_length: int = 2048,
            hf_token: Optional[str] = None,
            inference_mode: bool = False,
            use_flash_attention_2: bool = True,
    ) -> None:
        # Qwen3 configs can set `parallel_attn=null`, which some HF versions iterate over in `post_init`;
        # normalize it to an empty list before constructing the model to avoid TypeError.
        llm_cfg = QWEN3_MODELS[llm_backbone_id]
        LLMBackbone.__init__(self, llm_backbone_id)
        self.llm_family = llm_cfg["llm_family"]
        self.llm_max_length = llm_max_length
        self.inference_mode = inference_mode

        # Guard against HF setting ALL_PARALLEL_STYLES=None (optional deps missing) which breaks `post_init`.
        # Ensure it contains the qwen3 default style ("colwise") so validation passes.
        # if modeling_utils.ALL_PARALLEL_STYLES is None:
        #     modeling_utils.ALL_PARALLEL_STYLES = ["colwise", "rowwise"]

        # Load config first so we can patch `parallel_attn`.
        config = Qwen3ForCausalLM.config_class.from_pretrained(llm_cfg["hf_hub_path"], token=hf_token)
        # Some releases ship `parallel_attn` as `null` or as a list that gets validated against
        # `ALL_PARALLEL_STYLES` (which can be None if optional deps are missing). Force an empty list to
        # avoid `TypeError: argument of type 'NoneType' is not iterable` in `modeling_utils.post_init`.
        config.parallel_attn = []

        if not self.inference_mode:
            self.llm = llm_cfg["llm_cls"].from_pretrained(
                llm_cfg["hf_hub_path"],
                config=config,
                token=hf_token
            )
        else:
            self.llm = llm_cfg["llm_cls"]._from_config(config)

        self.llm.config.use_cache = False if not self.inference_mode else True
        if not self.inference_mode:
            self.llm.enable_input_require_grads()

        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_cfg["hf_hub_path"],
            model_max_length=self.llm_max_length,
            token=hf_token,
            padding_side="right",
        )
        assert self.tokenizer.padding_side == "right", "Tokenizer `padding_side` is not set to `right`!"


    @property
    def prompt_builder_fn(self) -> Type[PromptBuilder]:
        if (self.identifier == "qwen3-4b-base" or
                self.identifier == "qwen3-4b" or
                self.identifier == "qwen3-8b-base" or
                self.identifier == "qwen3-4b-awq"):
            return Qwen3ChatPromptBuilder
        elif self.identifier == "qwen3-4b-instruct":
            return Qwen3ChatPromptBuilder
        raise ValueError(f"No PromptBuilder defined for LLM Backbone `{self.identifier}`")

    @property
    def transformer_layer_cls(self) -> Type[nn.Module]:
        return Qwen3DecoderLayer

    @property
    def half_precision_dtype(self) -> torch.dtype:
        """LLaMa-2 was trained in BF16; see https://huggingface.co/docs/transformers/main/model_doc/llama2."""
        return torch.bfloat16
