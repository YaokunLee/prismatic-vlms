"""
textvqa_eval.py

Convenience wrapper to run LAVIS-based evaluation on TextVQA using Prismatic models.
"""

from dataclasses import dataclass

import draccus

from eval.vqa_eval import LAVISVQAEvalConfig, run_eval


@dataclass
class TextVQAEvalConfig(LAVISVQAEvalConfig):
    dataset: str = "textvqa"
    split: str = "val"


@draccus.wrap()
def main(cfg: TextVQAEvalConfig) -> None:
    run_eval(cfg)


if __name__ == "__main__":
    main()
