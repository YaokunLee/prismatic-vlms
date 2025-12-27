"""
Wrapper to register Prismatic with VLMEvalKit without editing site-packages.

Usage (example):
    python eval/VLMEvalKit/run_prismatic_vlmeval.py \\
        --data GQA \\
        --model prismatic-custom \\
        --work-dir outputs/prismatic \\
        --api-nproc 4

You can set model paths/backbones via CLI flags; defaults are provided.
"""

import sys
from functools import partial
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

import draccus

# Ensure the repo root is importable before importing VLMEvalKit
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prismatic_vlmeval_adapter import PrismaticVLMEvalModel

import vlmeval.vlm as vlm_mod
from vlmeval.config import supported_VLM


@dataclass
class PrismaticVLMEvalConfig:
    # Prismatic model wiring
    checkpoint: Path = Path(
        "/workspace/projects/prismatic-vlms/runs/prism-qwen3-dinosiglip+4b+stage-finetune+x7/checkpoints/latest-checkpoint.pt"
    )
    model_id: str = "prism-qwen3-dinosiglip+4b"
    vision_backbone_id: str = "dinosiglip-vit-so-224px"
    llm_backbone_id: str = "qwen3-4b-base"
    device: str = "cuda"
    arch: str = "gelu-mlp"
    image_resize: str = "resize-crop"
    max_new_tokens: int = 32
    do_sample: bool = False
    temperature: float = 0.7

    # VLMEvalKit run arguments (mirrors vlmeval/run.py parser)
    data: Tuple[str, ...] = ("GQA",)
    model: Tuple[str, ...] = ("prismatic-custom",)
    work_dir: str = "./outputs/vlmeval/prismatic"
    mode: str = "all"  # choices=['all','infer','eval']
    api_nproc: int = 4
    retry: Optional[int] = None
    judge_args: Optional[str] = None
    judge: Optional[str] = None
    verbose: bool = False
    ignore: bool = False
    reuse: bool = False
    reuse_aux: int = 1
    use_vllm: bool = False
    use_verifier: bool = False


def register_prismatic(cfg: PrismaticVLMEvalConfig):
    checkpoint = str(cfg.checkpoint)
    model_id = cfg.model_id
    vision_backbone_id = cfg.vision_backbone_id
    llm_backbone_id = cfg.llm_backbone_id
    device = cfg.device
    arch_specifier = cfg.arch
    image_resize_strategy = cfg.image_resize
    max_new_tokens = int(cfg.max_new_tokens)
    do_sample = bool(cfg.do_sample)
    temperature = float(cfg.temperature)

    # Expose the adapter class on vlmeval.vlm so run.py can find it
    vlm_mod.PrismaticVLMEvalModel = PrismaticVLMEvalModel

    supported_VLM["prismatic-custom"] = partial(
        PrismaticVLMEvalModel,
        checkpoint=checkpoint,
        model_id=model_id,
        vision_backbone_id=vision_backbone_id,
        llm_backbone_id=llm_backbone_id,
        arch_specifier=arch_specifier,
        image_resize_strategy=image_resize_strategy,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
    )


@draccus.wrap()
def main(cfg: PrismaticVLMEvalConfig):
    register_prismatic(cfg)

    # Rebuild sys.argv for vlmeval.run main
    argv = [sys.argv[0]]
    for d in cfg.data:
        argv += ["--data", d]
    for m in cfg.model:
        argv += ["--model", m]
    argv += ["--work-dir", cfg.work_dir, "--mode", cfg.mode, "--api-nproc", str(cfg.api_nproc)]
    if cfg.retry is not None:
        argv += ["--retry", str(cfg.retry)]
    if cfg.judge_args is not None:
        argv += ["--judge-args", cfg.judge_args]
    if cfg.judge is not None:
        argv += ["--judge", cfg.judge]
    if cfg.verbose:
        argv.append("--verbose")
    if cfg.ignore:
        argv.append("--ignore")
    if cfg.reuse:
        argv.append("--reuse")
    if cfg.reuse_aux is not None:
        argv += ["--reuse-aux", str(cfg.reuse_aux)]
    if cfg.use_vllm:
        argv.append("--use-vllm")
    if cfg.use_verifier:
        argv.append("--use-verifier")

    sys.argv = argv

    # Delay import so the registry is populated first
    try:
        import importlib

        vlm_run = importlib.import_module("vlmeval.run")
    except ModuleNotFoundError:
        # Fallback: load run.py from the VLMEvalKit repo root (editable install)
        import importlib.util
        import vlmeval

        repo_root = Path(vlmeval.__file__).resolve().parents[1]
        run_py = repo_root / "run.py"
        if not run_py.exists():
            raise ModuleNotFoundError(
                "Cannot import vlmeval.run and did not find run.py. "
                "Please install VLMEvalKit from source (pip install -e /path/to/VLMEvalKit)."
            )
        spec = importlib.util.spec_from_file_location("vlmeval_run_fallback", run_py)
        vlm_run = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(vlm_run)

    vlm_run.main()


if __name__ == "__main__":
    main()
