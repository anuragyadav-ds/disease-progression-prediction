# Disease Progression Intelligence: Regression and Model Interpretation

## Problem statement
Clinical research teams need to understand how baseline measurements relate to later disease progression scores. Can a reproducible regression benchmark outperform a simple median prediction on previously unseen patients?

## Why it matters
Reliable prediction requires more than a high R²: we need a baseline, an honest holdout, error magnitude, and uncertainty. The score is a research endpoint, not a diagnosis or treatment recommendation.

## Business / research questions
- Which features correlate with the progression score?
- Which model has the smallest cross-validated absolute error?
- Does the selected model generalize to the untouched test split?

## Audience
Healthcare data scientists and clinical research analysts.

## Dataset and attribution
Efron et al. diabetes benchmark, as distributed by scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html (442 observations, 10 features; use unscaled features).

## Approach
Numeric features; exploratory correlations; median baseline, Ridge, random forest and histogram gradient boosting; training-only model selection; held-out metrics, bootstrap MAE interval and permutation importance.

## Scope and limitations
Small historical benchmark; random split is not external or temporal validation. Permutation importance is associative, not causal. No clinical deployment or patient-level decisions.

## Start here: read the executed notebook
Open **analysis.ipynb** directly on GitHub. It contains actual tables, plots, numbered code cells, step-by-step explanations and reference findings. The notebook is the primary workflow. The retained command-line pipeline reproduces the core analysis; the expanded notebook adds visualizations and diagnostics.

## Run locally
Python 3.10+ recommended. Run from this project directory.
```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```
Or upload `analysis.ipynb` to Google Colab and run all cells (CPU). Four UCI notebooks download their datasets automatically; you can also set PORTFOLIO_DATA_FILE to a local source file before loading. The diabetes dataset is bundled with scikit-learn. No download required. Optional --data diabetes.csv with the original columns and target.

## Outputs
CSV audit and analytical tables, PNG visualizations, JSON evaluation metrics, and a serialized model when applicable. Review the notebook for method choices and evidence. Do not unpickle files from untrusted sources.

## Repository organization
- `analysis.ipynb`: narrative, executable workflow
- `run.py`: reproducible command-line pipeline
- `requirements.txt`: dependencies
- `tests/`: basic regression/validation tests
- `reference_results/`: outputs from an actual run against public data
- `.github/workflows/check.yml`: offline syntax/unit check

## Reference results
The CV-selected **ridge** model had held-out MAE **42.812 progression-score points** (median baseline 62.742; a 31.8% reduction). Test R² was 0.454; the simple case-bootstrap MAE interval was [36.087, 49.788]. The strongest permutation feature in this run was s1; this reflects model reliance, not causality. The residual error and modest R² show that substantial variation remains unexplained.

Reference outputs were generated from the real public dataset.

## Responsible use
This independent educational portfolio project is not a production or clinical/financial decision system. Dataset owners retain their respective rights. Cite the data source above.


## Notebook execution evidence
### Reference findings

The training-CV-selected **ridge** had holdout MAE **42.812**, against 62.742 for the median baseline (31.8% lower). Holdout R² = 0.454; the MAE bootstrap interval was [36.087, 49.788]. The largest mean permutation impact came from s1. This provides quantitative evidence that the model improves over a simple baseline, but leaves substantial unexplained variability.


The expanded notebook's outputs were captured from actual execution in Python. The included results are educational benchmark evidence, not products validated for deployment.
