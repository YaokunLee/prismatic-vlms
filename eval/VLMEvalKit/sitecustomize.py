"""
Autoload hook to register Prismatic with VLMEvalKit when this directory is on PYTHONPATH.

Place this folder on PYTHONPATH, then use VLMEvalKit CLI directly:
    PYTHONPATH=/workspace/projects/prismatic-vlms/eval/VLMEvalKit:$PYTHONPATH \\
    python -m vlmeval.run --data GQA --model prismatic-custom --work-dir outputs/vlmeval/prismatic

The defaults below can be edited if checkpoint/backbones change.
"""

from functools import partial
from pathlib import Path

try:
    import vlmeval.vlm as vlm_mod
    from vlmeval.config import supported_VLM
except Exception:
    # If VLMEvalKit is not installed, silently skip.
    raise

try:
    from prismatic_vlmeval_adapter import PrismaticVLMEvalModel
except Exception as exc:  # pragma: no cover - defensive
    raise ImportError("Failed to import PrismaticVLMEvalModel from prismatic_vlmeval_adapter.") from exc


DEFAULTS = dict(
    checkpoint=Path(
        "/workspace/projects/prismatic-vlms/runs/prism-qwen3-dinosiglip+4b+stage-finetune+x7/checkpoints/latest-checkpoint.pt"
    ),
    model_id="prism-qwen3-dinosiglip+4b",
    vision_backbone_id="dinosiglip-vit-so-224px",
    llm_backbone_id="qwen3-4b-base",
    arch_specifier="gelu-mlp",
    image_resize_strategy="resize-crop",
    device="cuda",
    max_new_tokens=32,
    do_sample=False,
    temperature=0.7,
)

# Make class visible under vlmeval.vlm for config.py lookup
vlm_mod.PrismaticVLMEvalModel = PrismaticVLMEvalModel

# Register into supported_VLM for CLI (--model prismatic-custom)
if "prismatic-custom" not in supported_VLM:
    supported_VLM["prismatic-custom"] = partial(PrismaticVLMEvalModel, **DEFAULTS)
