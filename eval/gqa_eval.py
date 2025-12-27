"""
gqa_eval.py

Convenience wrapper to run LAVIS-based evaluation on GQA using Prismatic models.
"""

from dataclasses import dataclass

import draccus

from eval.vqa_eval import LAVISVQAEvalConfig, run_eval


@dataclass
class GQAEvalConfig(LAVISVQAEvalConfig):
    dataset: str = "gqa"
    split: str = "val"


@draccus.wrap()
def main(cfg: GQAEvalConfig) -> None:
    run_eval(cfg)


if __name__ == "__main__":
    main()
