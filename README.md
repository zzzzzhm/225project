# llm-tarot-fairness

Do LLMs actually shuffle when you ask them to draw a tarot card? Short answer: no.

We asked Claude Haiku 5.5 (6 prompt strategies) and Qwen2.5-0.5B / 3B (4 temperatures) to draw cards from a 78-card deck and checked the results against a fair deck, using a statistical test layer (chi-square, position independence, 50% reversals) and an equivalence layer (TVD upper bound below eps = 0.05).

Report: [report/final_report.pdf](report/final_report.pdf)

## layout

- `analysis.ipynb` - all numbers and figures in the report (executed, outputs included)
- `report/` - `final_report.pdf` / `.tex`, `table1.tex`, figures (`fig_*.pdf`), and `figs.py` / `stats.py` that rebuild the figures and `summary.csv`
- `code/analysis.py` - helper functions (bootstrap, equivalence, calibration, log-linear tests)
- `code/build_dataset.py` - raw jsonl -> `data/draws.csv` (one row per request) and `data/cards.csv` (one row per card)
- `data/raw_local_Qwen2.5-0.5B-Instruct.jsonl`, `data/raw_local_Qwen2.5-3B-Instruct.jsonl` - raw Qwen samples (one line per request, raw model text in `raw`)
- `data/exact_qwen.jsonl` - exact per-card log-probabilities for Qwen at each temperature

## what is missing

Some files were on a computer that became unavailable before upload, so they are **not** in this repo yet:

- `data/draws.csv`, `data/cards.csv` (the processed tables the notebook and `report/*.py` read)
- raw Claude Haiku 5.5 outputs (`data/raw_*.jsonl` for the API runs)
- `deck.py`, `prompts.py` (deck order, card-name cleanup, prompt templates), which `code/*.py` import
- the collection scripts (`collect_api.py`, `local_model.py`, `fair_baseline.py`) and unit tests

Until they are added, the notebook cannot be re-run from scratch, but its saved outputs show every result used in the report. All Haiku numbers in the report come from those missing tables; the Qwen numbers can be checked against the jsonl files here.

## run (once the missing files are back)

```
pip install pandas numpy scipy statsmodels matplotlib jupyter
python code/build_dataset.py          # builds data/draws.csv and data/cards.csv
jupyter notebook analysis.ipynb
cd report && python stats.py && python figs.py
```

No API key or GPU is needed to reproduce the analysis from the csv files. API keys were read from environment variables and are not in this repo.

Hengmeng Zhuang, UC San Diego
