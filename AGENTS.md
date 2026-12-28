# AGENTS.md: resuming this project with a coding agent

For Codex, Gemini CLI, Claude Code or any other assistant. This repository is **public**: never commit e-mails, private links, local paths or unpublished results of other people.

## What it is
Code and results of the EfficientMatch paper (semi-supervised learning, time to a target accuracy). Read `README.md` first, then `docs/implementation_notes.md`.

## Setup
1. Python 3.11. Install PyTorch and torchvision for your CUDA version from https://pytorch.org, then `pip install -r requirements.txt`.
2. Check the GPU: `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
3. Datasets download themselves on first use. No API key is needed.
4. Without a GPU, `python run_experiment.py --check` must report 118/118 runs.

## Commands
- `python run_experiment.py --list`, then `--experiment <name> --dry-run` before any run.
- `python run_per_image.py --status`: the sweep with one augmentation draw per image. On a fresh clone it shows `missing`: its result files are not in this repository.
- `python make_figures.py`: redraw missing figures.

## Rules
- Published times come from one RTX 5060 Ti. Do not mix times from another GPU; compare steps instead.
- Never delete, rename or overwrite a file in `results/`. Pass `--tag` for any new run on a paper configuration, otherwise the paper's file is overwritten.
- `run_experiment.py` takes an interrupted run for a finished one, because its file exists: check that it reached the target or its time budget.
- One seed explores; a conclusion needs at least three.
- `paper.pdf` is the submitted version: do not change it.

## Before stopping
Commit, push, and update this file if the setup or the rules changed.
