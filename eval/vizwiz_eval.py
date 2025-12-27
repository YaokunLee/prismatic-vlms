"""
vizwiz_eval.py

Convenience wrapper to run LAVIS-based evaluation on VizWiz using Prismatic models.
"""

from dataclasses import dataclass

import draccus

from eval.vqa_eval import LAVISVQAEvalConfig, run_eval


@dataclass
class VizWizEvalConfig(LAVISVQAEvalConfig):
    dataset: str = "vizwiz"
    split: str = "val"


@draccus.wrap()
def main(cfg: VizWizEvalConfig) -> None:
    run_eval(cfg)


if __name__ == "__main__":
    main()
