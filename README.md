# Instruction-based Content Watermarking

How much of a language model’s watermark survives downstream fine-tuning, and how well does the model still follow instructions? This repository studies those questions using acrostics, KGW token watermarks, and hybrids that carry both signals in the same response.

[Hybrid AMR protocol](experiments/fresh/fresh_protocol.md) · [Training loop](experiments/fresh/fresh_train.py) · [Scoring](experiments/fresh/fresh_score.py) · [Tests](tests/)

## Start here

Run commands from the repository root. Use Python 3.11 or newer. Listing model configurations is a quick check that does not launch training.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/cli.py --list-models
```

## Repository guide

| Directory | What to look for |
| --- | --- |
| [src/](src/) | Watermark detectors, [supervised fine-tuning](src/sft_train.py), [GRPO training](src/grpo_train.py), and [robustness evaluation](src/finetune_robustness.py) |
| [experiments/fresh/](experiments/fresh/) | Hybrid pilot with an unmarked starting model, training objectives, scoring, and a Slurm job script |
| [tests/](tests/) | CPU tests for reward calculations, gradients, intervention timing, and end-to-end training on small models |
| [scripts/](scripts/) | Batch launchers and experiment runners |
| [analysis/](analysis/) | Log parsing, summary tables, and plots |
| [docs/legacy/](docs/legacy/) | Historical guides that use the original flat directory layout |

The [ICW-IF reference implementation](src/icw_if_reference/) includes its [upstream license](src/icw_if_reference/LICENSE).

## Hybrid watermark experiments

The [placement experiment](src/placement_train.py) varies when rehearsal runs during supervised fine-tuning (SFT) and reinforcement learning (GRPO). The [fresh student pilot](experiments/fresh/fresh_protocol.md) starts from an unmarked Qwen model and measures detection before training, after SFT, and after GRPO. Its comparisons separate the effects of task feedback, rehearsal frequency, and protection of each watermark signal.

### Run the CPU tests

The suite uses small models and the real Qwen tokenizer. Cache the tokenizer and NLTK data once before running offline. The tests were checked with PyTorch 2.8.0, Transformers 4.57.0, TRL 0.29.0, and PEFT 0.18.1.

```bash
python -m nltk.downloader punkt punkt_tab
PYTHONPATH=src python - <<'PY'
from transformers import AutoTokenizer
from utility_amr import BASE, BASE_REVISION

AutoTokenizer.from_pretrained(BASE)
AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
PY
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONPATH=src:experiments/fresh:tests \
  python -m unittest discover -s tests -v
```

### Prepare a Klone run

The [staging script](experiments/fresh/stage_fresh.py) checks the archived inputs against the [original manifest](experiments/fresh/placement.sha256) and builds a new, self-contained code directory. It requires the original private prompt design. The destination must be a new directory.

```bash
python experiments/fresh/stage_fresh.py /path/to/new-run --design /path/to/design.json
(cd /path/to/new-run && sha256sum --check code.sha256)
```

Staging does not submit a job. The [Slurm script](experiments/fresh/fresh.sbatch) uses UW Hyak paths, an existing environment, and cached model files. Review those settings before submitting from the staged directory.

## Working with existing runs

Use the paths above when adapting commands from the historical guides. For example, run `python src/cli.py` for the CLI and `python scripts/compare_models.py --help` for model comparisons. Keep run outputs under `outputs/`. Generated figures, logs, checkpoints, and private experiment inputs stay local.
