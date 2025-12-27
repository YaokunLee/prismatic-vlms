"""
ocidref_eval.py

Convenience wrapper to run LAVIS-style evaluation on OCID-Ref using Prismatic models.
Note: LAVIS may not ship OCID-Ref by default; ensure you have a compatible dataset builder registered
or adapt `dataset` to the name you provide to `load_dataset`.
"""

from dataclasses import dataclass

import draccus

from eval.vqa_eval import LAVISVQAEvalConfig, run_eval


@dataclass
class OCIDRefEvalConfig(LAVISVQAEvalConfig):
    dataset: str = "ocid-ref"
    split: str = "val"


@draccus.wrap()
def main(cfg: OCIDRefEvalConfig) -> None:
    run_eval(cfg)


if __name__ == "__main__":
    main()
