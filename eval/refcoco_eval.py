"""
refcoco_eval.py

Convenience wrapper to run LAVIS-based evaluation on RefCOCO/RefCOCO+/RefCOCOg using Prismatic models.
Note: set `dataset` to one of {"refcoco", "refcoco+", "refcocog"} via CLI if you want a variant.
"""

from dataclasses import dataclass

import draccus

from eval.vqa_eval import LAVISVQAEvalConfig, run_eval


@dataclass
class RefCOCOEvalConfig(LAVISVQAEvalConfig):
    dataset: str = "refcoco"
    split: str = "val"


@draccus.wrap()
def main(cfg: RefCOCOEvalConfig) -> None:
    run_eval(cfg)


if __name__ == "__main__":
    main()
