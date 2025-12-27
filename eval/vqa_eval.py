"""
vqa_eval.py

LAVIS-style VQA evaluation harness for Prismatic models.

- Mirrors repo entrypoints (dataclass + @draccus.wrap)
- Uses LAVIS dataset builders for benchmarks like vqav2/gqa/textvqa/vizwiz
- Wraps PrismaticVLM to provide a LAVIS-compatible `predict_answers` API
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import draccus
import torch
from PIL import Image

from prismatic.models.materialize import get_llm_backbone_and_tokenizer, get_vision_backbone_and_transform
from prismatic.models.vlms.prismatic import PrismaticVLM

# Optional import: only needed when you actually run evaluation
try:
    from lavis.datasets.builders import load_dataset
except ImportError as e:  # pragma: no cover - informative error for missing dep
    load_dataset = None
    _lavis_import_error = e
else:
    _lavis_import_error = None


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _vqa_score(pred: str, answers: List[str]) -> float:
    counts = {}
    for ans in answers:
        ans_n = _normalize(ans)
        counts[ans_n] = counts.get(ans_n, 0) + 1
    pred_n = _normalize(pred)
    return min(counts.get(pred_n, 0) / 3.0, 1.0)


def _batchify(items: List[dict], batch_size: int) -> Iterable[List[dict]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


class PrismaticForLAVIS(torch.nn.Module):
    """Adapter that provides the `predict_answers` API LAVIS evaluators expect."""

    def __init__(
        self,
        vlm: PrismaticVLM,
        image_transform,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
    ) -> None:
        super().__init__()
        self.vlm = vlm
        self.image_transform = image_transform
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature

    @torch.inference_mode()
    def predict_answers(self, samples: dict, **_: int) -> List[str]:
        """Converts LAVIS samples to prismatic inputs and returns strings."""
        if "text_input" in samples:
            questions = samples["text_input"]
        else:
            questions = samples["question"]

        raw_images = samples["image"]
        # Handle either a stacked Tensor or a list of PIL images
        if isinstance(raw_images, torch.Tensor):
            images_t = raw_images
        else:
            proc = [self.image_transform(im if isinstance(im, Image.Image) else Image.fromarray(im)) for im in raw_images]
            images_t = torch.stack(proc)

        prompts = []
        for q in questions:
            builder = self.vlm.get_prompt_builder()
            builder.add_turn("human", f"<image>\n{q}")
            prompts.append(builder.get_prompt())

        outs = self.vlm.generate_batch(
            pixel_values=images_t.to(self.vlm.device),
            texts=prompts,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            temperature=self.temperature,
        )
        # lavis expects list[str]
        return [out if isinstance(out, str) else str(out) for out in outs]


@dataclass
class LAVISVQAEvalConfig:
    dataset: str  # e.g., "vqav2", "gqa", "textvqa", "vizwiz"
    split: str = "val"  # lavis split name
    checkpoint: Path = Path("runs/latest.pt")
    model_id: str = "prism-dinosiglip+7b"
    vision_backbone_id: str = "dinosiglip-vit-so-224px"
    llm_backbone_id: str = "vicuna-v15-7b"
    arch_specifier: str = "gelu-mlp"
    image_resize_strategy: str = "resize-crop"
    hf_token: Optional[str] = None  # HF token or env var key
    llm_max_length: int = 2048
    batch_size: int = 4
    max_new_tokens: int = 32
    do_sample: bool = False
    temperature: float = 0.7
    max_examples: Optional[int] = None
    num_workers: int = 4
    device: str = "cuda"


@draccus.wrap()
def main(cfg: LAVISVQAEvalConfig) -> None:
    run_eval(cfg)


def run_eval(cfg: LAVISVQAEvalConfig) -> None:
    if load_dataset is None:
        raise ImportError(
            "LAVIS is not installed. `pip install salesforce-lavis` (and ensure dependencies) to run this script."
        ) from _lavis_import_error

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Build backbones + transforms
    vision_backbone, image_transform = get_vision_backbone_and_transform(
        cfg.vision_backbone_id, cfg.image_resize_strategy
    )
    llm_backbone, _ = get_llm_backbone_and_tokenizer(
        cfg.llm_backbone_id, llm_max_length=cfg.llm_max_length, hf_token=cfg.hf_token, inference_mode=True
    )

    vlm = PrismaticVLM.from_pretrained(
        pretrained_checkpoint=cfg.checkpoint,
        model_id=cfg.model_id,
        vision_backbone=vision_backbone,
        llm_backbone=llm_backbone,
        arch_specifier=cfg.arch_specifier,
        enable_mixed_precision_training=True,
    )
    vlm.to(device)
    vlm.eval()

    adapter = PrismaticForLAVIS(
        vlm=vlm,
        image_transform=image_transform,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=cfg.do_sample,
        temperature=cfg.temperature,
    )

    dataset = load_dataset(cfg.dataset, cfg.split)
    if cfg.max_examples is not None:
        dataset = torch.utils.data.Subset(dataset, list(range(min(cfg.max_examples, len(dataset)))))

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=getattr(dataset, "collate_fn", None),
    )

    total, correct = 0.0, 0.0
    for batch in dataloader:
        # Some LAVIS datasets return nested dicts with "answer" or "answers"
        answers_gt = batch.get("answers", batch.get("answer"))
        preds = adapter.predict_answers(batch)
        if answers_gt is None:
            continue

        if isinstance(answers_gt, list) and len(answers_gt) == len(preds) and isinstance(answers_gt[0], list):
            # List of answer lists (VQA style)
            for gold, pred in zip(answers_gt, preds):
                total += 1
                correct += _vqa_score(pred, gold)
        else:
            # Fallback: exact match with normalization
            for gold, pred in zip(answers_gt, preds):
                total += 1
                correct += float(_normalize(pred) == _normalize(gold))

    acc = correct / total if total > 0 else math.nan
    print(f"[LAVIS VQA Eval] Dataset={cfg.dataset} Split={cfg.split} | Examples={int(total)} | Accuracy={acc:.3%}")


if __name__ == "__main__":
    main()
