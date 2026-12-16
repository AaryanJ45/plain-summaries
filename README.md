# Plain Summaries

Fine-tuned BART-base and Flan-T5-base vs prompted Gemini (`gemini-3.8-flash`, basic and guided prompts) at writing plain-language summaries of research papers. Tested on SciTechNews and 24 recent AI papers, plus the same models fine-tuned on cleaned training summaries.

## Results

SciTechNews test papers (150):

![SciTechNews results](results/figures/scitechnews.png)

Recent AI papers (24):

![Recent papers results](results/figures/recent.png)

Fine-tuning on cleaned summaries (no invented quotes or names), BART-base:

![Cleaning results](results/figures/cleaning.png)

Tables: [results/summary_scitechnews.md](results/summary_scitechnews.md), [results/summary_recent.md](results/summary_recent.md). Example summaries: [results/examples.md](results/examples.md).

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env          # add your Gemini API key
python scripts/prepare_data.py
```

1. Fine-tune with `notebooks/01_finetune_bart.ipynb` and `notebooks/02_finetune_flan_t5.ipynb` (Colab) or the versions in `notebooks/kaggle/`. For the cleaned-summary runs, `python scripts/clean_training_targets.py`, then `notebooks/kaggle/03` to `05`. Put the models in `models/` and the predictions in `results/predictions/`.
2. `python scripts/fetch_arxiv.py <arxiv ids>` for the recent papers, then `python scripts/run_local_models.py --system bart --dataset recent` (and `flan_t5`).
3. `python scripts/run_gemini.py --dataset scitechnews --subset --limit 150` (and `--prompt guided`, and `--dataset recent`).
4. `python scripts/evaluate.py --dataset scitechnews` and `--dataset recent`, `python scripts/count_invented.py scitechnews`, then `python scripts/make_figures.py`.
5. Demo: `uvicorn api.app:app` and open http://127.0.0.1:8000.
