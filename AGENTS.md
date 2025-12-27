# Repository Guidelines

## Project Structure & Module Organization
Core library code lives under `prismatic/`, with subpackages for `models`, `training`, `preprocessing`, and `util`. High-level configs (dataset recipes, model registries) are in `prismatic/conf`. Entry-point scripts sit in `scripts/`: `preprocess.py` prepares data, `pretrain.py` launches multi-GPU training, and `generate.py` exposes a CLI for inference. Shared tooling is defined at the repo root (`Makefile`, `pyproject.toml`, `README.md`), and assets such as additional dataset helpers live in `scripts/additional-datasets/`.

## Build, Test, and Development Commands
Set up the environment with `pip install -e .` (run from the repo root). Apply lint/format checks using `make check`; autofix with `make autoformat`. Clean stray build artifacts via `make clean`. Launch a training job with `torchrun --standalone --nnodes 1 --nproc-per-node 8 scripts/pretrain.py ...`, swapping the flags for your model/dataclass IDs. Use `python scripts/generate.py --model-id prism-dinosiglip+7b --image sample.jpg --prompt "Describe the scene"` to smoke-test inference.

## Coding Style & Naming Conventions
Python code follows Black and Ruff rules with a 121-character width (see `pyproject.toml`). Prefer dataclass-driven configs and keep new modules type-annotated (`prismatic/py.typed` ships typing metadata). Name new configs descriptively (e.g., `dinosiglip_vicuna_7b`) to match the registry’s “backbone+LLM+scale” cadence, and mirror existing file-level organization (vision backbones under `models/backbones/vision`, etc.).

## Testing Guidelines
There is no standalone test suite; rely on targeted smoke tests. Before opening a PR, run `make check`, execute the relevant script (`scripts/pretrain.py` for training flows, `scripts/generate.py` for inference), and, when touching dataset code, rerun `python scripts/preprocess.py --dataset_id ...` on a small sample to verify schema changes. For distributed changes, validate with a minimal `torchrun --nproc-per-node 2` job to confirm FSDP/DDP wiring.

## Commit & Pull Request Guidelines
Follow the existing concise, imperative commit style (`Hot-fix - pin TIMM version to 0.9.10`). Each logical change gets its own commit to ease cherry-picks. PRs should include: a short summary, motivation/context, explicit testing notes (`make check`, sample `torchrun` invocation), linked issues if applicable, and screenshots/log excerpts for user-facing output. Coordinate any additions to pretrained model weights or configs with `prismatic/models/registry.py` updates and mention licensing implications in the PR body when introducing new backbones or datasets.
