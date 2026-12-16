"""Build the Colab and Kaggle notebooks in notebooks/ from the code in src/ and scripts/.

    python scripts/build_notebooks.py

Each notebook writes the project's real source files into Colab with
%%writefile, so Colab runs exactly the code in this repo. Rerun this
script after changing anything in src/ or scripts/.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = "colab"            # "colab" or "kaggle"; main() sets it for each build
COLAB_ROOT = "/content/plain-summaries"
MODELS_ROOT = "/content/models"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def project_files(paths: list) -> list:
    dirs = sorted({str(Path(COLAB_ROOT, p).parent) for p in paths})
    cells = [md("## Project code\nWritten from this repo by `scripts/build_notebooks.py`. Edit the repo, "
                "not these cells, then rebuild the notebooks."),
             code(f"!mkdir -p {' '.join(dirs)}\n!touch {COLAB_ROOT}/src/plainsum/__init__.py")]
    for path in paths:
        cells.append(code(f"%%writefile {COLAB_ROOT}/{path}\n" + (ROOT / path).read_text()))
    cells.append(code(f"import sys\nsys.path.insert(0, '{COLAB_ROOT}/src')\n%cd {COLAB_ROOT}"))
    return cells


def setup_cell() -> dict:
    one_gpu = ""
    if PLATFORM == "kaggle":
        # "GPU T4 x2" would silently run DataParallel with an effective batch of 32 and doubled loss values.
        one_gpu = 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one GPU keeps the recipe (batch 16) and the loss scale as designed\n'
    return code("import os\n" + one_gpu + """os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # less fragmentation, set before torch loads
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install "transformers>=5,<6" accelerate sentencepiece rouge-score textstat wordfreq python-dotenv
""")


def drive_cell() -> dict:
    if PLATFORM == "kaggle":
        return code("""
# Everything in /kaggle/working is kept as the notebook's Output when you "Save Version".
import os
OUT_ROOT = '/kaggle/working/output'
CKPT_ROOT = '/kaggle/temp/checkpoints'   # big, and not worth keeping in the saved output
os.makedirs(f'{OUT_ROOT}/predictions', exist_ok=True)
print('Saving to', OUT_ROOT)
""")
    return code("""
# Results go to Google Drive so they survive a Colab disconnect.
SAVE_TO_DRIVE = True

import os
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT_ROOT = '/content/drive/MyDrive/plain-summaries'
else:
    OUT_ROOT = '/content/output'
CKPT_ROOT = f'{OUT_ROOT}/checkpoints'
os.makedirs(f'{OUT_ROOT}/predictions', exist_ok=True)
print('Saving to', OUT_ROOT)
""")



def recent_cell() -> dict:
    if PLATFORM == "kaggle":
        return code("""
import glob
# Attach papers.jsonl as a Kaggle dataset (Add Input -> Upload) to include this step.
found = glob.glob('/kaggle/input/**/papers.jsonl', recursive=True)
if found:
    predict(data.load_recent_papers(found[0]), f'{OUT_ROOT}/predictions/{RUN_NAME}_recent.jsonl')
else:
    print('No papers.jsonl attached; run scripts/run_local_models.py on your laptop for the recent papers.')
""")
    return code("""
from google.colab import files
uploaded = files.upload()   # choose papers.jsonl
if uploaded:
    name = next(iter(uploaded))
    predict(data.load_recent_papers(name), f'{OUT_ROOT}/predictions/{RUN_NAME}_recent.jsonl')
""")


def training_notebook(system: str, title: str, model_dir: str, timing: str, run_name: str = None, targets: str = None) -> dict:
    run_name = run_name or system
    if system == "bart":
        size_cell = """# 'base' = 140M parameters, ~20 min on a T4. 'large' = 400M, ~2 h, and only fits a 15 GB GPU with
# gradient checkpointing (already on for large). Predictions and file names are the same either way.
BART_SIZE = 'base'
BASE_MODEL = 'facebook/bart-base' if BART_SIZE == 'base' else None
OVERRIDES = ({'lr': 5e-5, 'batch_size': 4, 'grad_accum': 4, 'grad_checkpoint': False}
             if BART_SIZE == 'base' else {})
"""
    else:
        size_cell = "BASE_MODEL = None\nOVERRIDES = {}\n"
    targets_cell = ""
    if targets:
        targets_cell = f"""
# 'clean' = summaries with the invented institutions, names and quotes removed (data/clean_targets.json).
# 'original_subset' = the same papers with the original summaries (the control).
TARGETS = '{targets}'
"""
    if PLATFORM == "kaggle":
        where = """**Before running (Kaggle):** right panel → Session options → Accelerator **GPU P100**, and Internet **On**
(needs a phone-verified account). Easiest: **Save Version → Save & Run All (Commit)**, which runs without the tab
open. Then open the saved version's **Output** tab and download `output/`.

**Outputs** (`/kaggle/working/output/`):
- `models/{model_dir}/`: the fine-tuned model. Download it into the repo's `models/`.
- `predictions/{system}_scitechnews.jsonl` (and `_recent.jsonl` if a `papers.jsonl` is attached as a dataset):
  copy into the repo's `results/predictions/`."""
    else:
        where = """**Before running:** Runtime → Change runtime type → **T4 GPU** (or better). Then Runtime → Run all.

**Outputs** (in Google Drive under `MyDrive/plain-summaries/`):
- `models/{model_dir}/`: the fine-tuned model. Download this folder into the repo's `models/` for the web app.
- `predictions/{system}_scitechnews.jsonl` and `predictions/{system}_recent.jsonl`: copy into the repo's `results/predictions/`."""
    where = where.format(model_dir=model_dir, system=system)
    cells = [
        md(f"""
# {title}

Fine-tunes on SciTechNews (paper abstract + introduction → journalist summary), then writes
predictions for the test papers and, if you upload it, your recent-papers file.

{where}

{timing}
"""),
        setup_cell(),
        *project_files(["src/plainsum/data.py", "src/plainsum/seq2seq.py"] + (["data/clean_targets.json"] if targets else [])),
        md("## Settings"),
        code(f"""
SYSTEM = '{system}'
RUN_NAME = '{run_name}'   # prefix of the prediction file names
MODEL_DIR = '{MODELS_ROOT}/{model_dir}'   # local disk; only the final model is copied to the output folder

# True = 40 training papers and 1 epoch, to check the notebook runs end to end (~5 min).
QUICK_RUN = False
{targets_cell}

{size_cell}
# 'subset' = the 300 test papers in data/eval_subset_ids.txt (same ones Gemini uses on the free tier).
# 'all'    = all 1,000 test papers (about 3x longer).
TEST_SET = 'subset'
"""),
        drive_cell(),
        md("## Data"),
        code("""
from plainsum import data, seq2seq

train_examples, dev_examples = data.train_dev_split(data.load_scitechnews('validation'))
test_examples = data.load_scitechnews('test')
if TEST_SET == 'subset':
    keep = set(data.eval_subset_ids(test_examples))
    test_examples = [ex for ex in test_examples if ex['id'] in keep]

overrides = dict(OVERRIDES)
if QUICK_RUN:
    train_examples, dev_examples, test_examples = train_examples[:40], dev_examples[:10], test_examples[:8]
    overrides = {**overrides, 'epochs': 1}
print(len(train_examples), 'train /', len(dev_examples), 'dev /', len(test_examples), 'test')
print('\\nExample input:', train_examples[0]['source'][:500], '...')
print('\\nJournalist summary:', train_examples[0]['reference'])
"""),
        *([md("## Training summaries"), code("""
import json
clean = json.load(open('data/clean_targets.json'))   # id -> summary without invented institutions, names and quotes
train_examples = [ex for ex in train_examples if ex['id'] in clean]
dev_examples = [ex for ex in dev_examples if ex['id'] in clean]
if TARGETS == 'clean':
    train_examples = [{**ex, 'reference': clean[ex['id']]} for ex in train_examples]
    dev_examples = [{**ex, 'reference': clean[ex['id']]} for ex in dev_examples]
print(TARGETS, ':', len(train_examples), 'train /', len(dev_examples), 'dev')
print('\\nExample summary:', train_examples[0]['reference'])
""")] if targets else []),
        md("## Fine-tune\nKeeps the epoch with the lowest dev loss."),
        code("""
# Epoch checkpoints go to CKPT_ROOT (Drive on Colab, ~5 GB for BART-large). If the session drops,
# rerun the cells from the top and this one resumes from the last finished epoch.
ckpt_dir = f"{CKPT_ROOT}/{SYSTEM}" + ('_quick' if QUICK_RUN else '')
trainer = seq2seq.train(SYSTEM, train_examples, dev_examples, MODEL_DIR, base_model=BASE_MODEL,
                        checkpoint_dir=ckpt_dir, **overrides)
for row in trainer.state.log_history:
    if 'eval_loss' in row:
        print(f"epoch {row['epoch']:.0f}: dev loss {row['eval_loss']:.3f}")
"""),
        code("""
import shutil
drive_model_dir = f'{OUT_ROOT}/models/' + os.path.basename(MODEL_DIR)
shutil.copytree(MODEL_DIR, drive_model_dir, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('checkpoints'))
print('Model saved to', drive_model_dir)
"""),
        md("## Test predictions\nWritten in batches, so if the session disconnects you can rerun this cell and it continues."),
        code("""
import torch
model, tokenizer = seq2seq.load(MODEL_DIR)
if torch.cuda.is_available() and SYSTEM == 'bart':
    model = model.half()  # faster generation; T5 stays in full precision

def predict(examples, out_path, chunk=16):
    done = {r['id'] for r in data.read_jsonl(out_path)} if os.path.exists(out_path) else set()
    todo = [ex for ex in examples if ex['id'] not in done]
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        summaries = seq2seq.generate(model, tokenizer, [ex['source'] for ex in batch], SYSTEM, batch_size=8)
        for ex, summary in zip(batch, summaries):
            data.append_jsonl(out_path, {'id': ex['id'], 'summary': summary})
        print(f'{len(done) + i + len(batch)}/{len(examples)}')

predict(test_examples, f'{OUT_ROOT}/predictions/{RUN_NAME}_scitechnews.jsonl')
"""),
        code("""
preds = {r['id']: r['summary'] for r in data.read_jsonl(f'{OUT_ROOT}/predictions/{RUN_NAME}_scitechnews.jsonl')}
for ex in test_examples[:3]:
    print('PAPER:', ex['title'])
    print('MODEL:', preds[ex['id']])
    print('JOURNALIST:', ex['reference'], '\\n')
"""),
        md("## Recent papers (optional)\nUpload `data/recent_papers/papers.jsonl` from the repo. Skip this cell if you "
           "don't have it yet; `scripts/run_local_models.py` can do it on your laptop later."),
        recent_cell(),
    ]
    return notebook(cells)


def evaluation_notebook() -> dict:
    cells = [
        md("""
# Evaluate all systems (GPU)

Runs `scripts/evaluate.py` with the larger factuality model and the certainty model, which
are slow on a laptop. Uses the same code as running it locally.

**Before running:** T4 GPU runtime. Put every predictions file
(`bart_*.jsonl`, `flan_t5_*.jsonl`, `gemini-basic_*.jsonl`, ...) in `MyDrive/plain-summaries/predictions/`.
For the recent papers, also put `papers.jsonl` in `MyDrive/plain-summaries/`.

Results land in `MyDrive/plain-summaries/results/`: copy them into the repo's `results/`.
Takes ~20-40 min for 300 papers × 5 systems.
"""),
        setup_cell(),
        *project_files(["src/plainsum/data.py", "src/plainsum/seq2seq.py", "src/plainsum/metrics.py",
                        "scripts/prepare_data.py", "scripts/evaluate.py"]),
        drive_cell(),
        code("""
NLI_MODEL = 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'

!PYTHONPATH=src python scripts/prepare_data.py
!mkdir -p results/predictions data/recent_papers
!cp {OUT_ROOT}/predictions/*.jsonl results/predictions/
!ls results/predictions
"""),
        code("""
!PYTHONPATH=src python scripts/evaluate.py --dataset scitechnews --certainty --nli-model {NLI_MODEL}
"""),
        code("""
if os.path.exists(f'{OUT_ROOT}/papers.jsonl'):
    !cp {OUT_ROOT}/papers.jsonl data/recent_papers/papers.jsonl
    !PYTHONPATH=src python scripts/evaluate.py --dataset recent --certainty --nli-model {NLI_MODEL}
"""),
        code("""
!mkdir -p {OUT_ROOT}/results && cp results/scores_*.jsonl results/summary_* {OUT_ROOT}/results/
print('Copied results to', OUT_ROOT + '/results')
"""),
    ]
    return notebook(cells)


def notebook(cells: list) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main():
    global PLATFORM, COLAB_ROOT, MODELS_ROOT
    for platform, outdir in (("colab", "notebooks"), ("kaggle", "notebooks/kaggle")):
        PLATFORM = platform
        if platform == "kaggle":
            COLAB_ROOT, MODELS_ROOT = "/kaggle/working/plain-summaries", "/kaggle/temp/models"
        notebooks = {
            "01_finetune_bart.ipynb": training_notebook(
                "bart", "Fine-tune BART", "bart-scitechnews",
                "**Time on a T4/P100:** base ~20 min, large ~2 h, plus ~10-15 min predicting the 300-paper subset."),
            "02_finetune_flan_t5.ipynb": training_notebook(
                "flan_t5", "Fine-tune Flan-T5-base", "flan-t5-scitechnews",
                "**Time on a T4/P100:** roughly 1-1.5 h training (8 epochs) + ~10 min predicting."),
        }
        if platform == "colab":
            notebooks["03_evaluate.ipynb"] = evaluation_notebook()
        else:
            notebooks["03_finetune_bart_clean.ipynb"] = training_notebook(
                "bart", "Fine-tune BART-base on cleaned summaries", "bart-base-clean-scitechnews",
                "**Time on a T4/P100:** about 15 min training + ~10 min predicting.",
                run_name="bart_base_clean", targets="clean")
            notebooks["04_finetune_bart_control.ipynb"] = training_notebook(
                "bart", "Fine-tune BART-base on the same papers, original summaries", "bart-base-control-scitechnews",
                "**Time on a T4/P100:** about 15 min training + ~10 min predicting.",
                run_name="bart_base_subset", targets="original_subset")
            notebooks["05_finetune_flan_t5_clean.ipynb"] = training_notebook(
                "flan_t5", "Fine-tune Flan-T5-base on cleaned summaries", "flan-t5-clean-scitechnews",
                "**Time on a T4/P100:** about 45-50 min training + ~10 min predicting.",
                run_name="flan_t5_clean", targets="clean")
        (ROOT / outdir).mkdir(exist_ok=True)
        for name, nb in notebooks.items():
            (ROOT / outdir / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
            print("wrote", outdir + "/" + name)


if __name__ == "__main__":
    main()
