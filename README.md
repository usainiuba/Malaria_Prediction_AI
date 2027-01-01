# MalariaScan AI

A small, reproducible machine-learning project that estimates malaria risk in children under five from survey data, with a Flask web interface. I built it as an academic/portfolio project to practise doing ML on real public-health data *honestly*: leak-free splits, recall-focused evaluation, and a website that tells you when the model is weak.

> **This is not a medical device.** It cannot diagnose malaria, and nobody should start or stop treatment because of it. Malaria is confirmed only by a rapid diagnostic test (RDT) or microscopy.

## Problem statement

Malaria is a leading cause of illness and death in Nigerian children. Confirmatory testing is the standard of care, but it is not always immediately available. The question this project explores: **how much can a few simple, cheap-to-collect answers (age, sex, recent fever, location, household wealth, net use) tell us about a child's laboratory malaria result?** The honest answer depends on the data, so the project reports whatever the data supports, including "not much".

## Objectives

1. Turn raw DHS survey files into a clean, documented modelling table.
2. Train and compare several classifiers without data leakage.
3. Evaluate with recall, ROC-AUC and a confusion matrix, not accuracy alone.
4. Serve the saved model through a web form that only asks for features the model really uses.
5. Make every number on the website traceable to a file produced by the training run.

## Dataset

| | |
|---|---|
| Intended source | Nigeria Malaria Indicator Survey 2021 (NMIS 2021), DHS Program. Nigeria DHS 2018 can be used the same way. |
| Files | `PR` (Household Member Recode) and optionally `KR` (Children's Recode), Stata `.DTA` |
| Unit | One row per child aged 6-59 months with a valid lab result |
| Target | Malaria parasites on blood smear (**microscopy**, default) or RDT, set in `config.py` |
| Features | Age (months), sex, fever in last 2 weeks (from KR), residence, state, wealth quintile, mosquito-net use. Hemoglobin is optional and off by default because it needs a blood test. |

The survey data are **not** in this repository: DHS data are free for registered users but may not be redistributed. See [`dataset/README.md`](dataset/README.md) for how to download and where to put them. Variable names in `config.py` follow DHS conventions and must be verified against the Recode Manual for your download (`python prepare_data.py --list-columns` helps).

## Technologies

Python 3.10+, pandas, NumPy, scikit-learn, SciPy, joblib, matplotlib, Flask, gunicorn, Chart.js (CDN), plain HTML/CSS/JavaScript.

## How it fits together

```
dataset/raw/*.DTA ──prepare_data.py──▶ dataset/processed/malaria_children.csv
                                        + feature_manifest.json + reports/dataset_summary.json
                      ──train_model.py──▶ models/malaria_model.joblib + model_config.json
                                        + reports/metrics.json, model_evaluation.txt, visualizations/*.png
                      ──app.py (Flask)──▶ / · /predict · /dashboard · /about · POST /api/predict
```

The prediction form is generated from `models/model_config.json`, so it cannot drift out of sync with the trained model. Inputs outside the training range or not among the known categories are rejected.

## Folder structure

```
malaria_prediction_ai/
├── app.py               Flask app
├── config.py            all settings: variable names, features, target, thresholds
├── prepare_data.py      step 1: raw DHS -> clean CSV
├── train_model.py       step 2: train, compare, evaluate, save
├── predict.py           loads the model; validation + prediction (also a CLI test)
├── requirements.txt  Dockerfile  render.yaml  .gitignore
├── dataset/raw/         <- put DHS files here (not committed)
├── dataset/processed/   generated
├── models/              generated: model + config
├── reports/             generated: metrics.json, model_evaluation.txt, visualizations/
├── templates/           base, index, predict, dashboard, about, error
├── static/css|js|images
├── notebooks/exploratory_data_analysis.ipynb
├── docs/DEPLOYMENT.md
└── tests/               automated end-to-end test (uses a fake fixture, see below)
```

## Installation

```bash
cd malaria_prediction_ai
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset setup

1. Register at the DHS Program website and request access to *Nigeria MIS 2021*.
2. Download the **PR** (and optionally **KR**) files in **Stata** format.
3. Put the `.zip` or `.DTA` files in `dataset/raw/`.
4. `python prepare_data.py --list-columns` and compare with `PR_VARS` / `KR_VARS` in `config.py`. Fix any differing names.

## Train the model

```bash
python prepare_data.py          # builds the processed CSV; check the printed row counts and target labels
python train_model.py           # trains 4 models, saves the best
python train_model.py --tune    # optional: randomized hyper-parameter search (slower)
```

`prepare_data.py` stops with a clear message if a required variable is missing or if the code you call "positive" does not carry a positive label. Read what it prints.

Tuning knobs (all in `config.py`): `TARGET_SOURCE`, `AGE_RANGE`, `INCLUDE_HEMOGLOBIN`, `TARGET_RECALL`, `WEAK_AUC`, `USE_SURVEY_WEIGHTS`, `TUNE_ITER`, and the `FEATURES` list. Model defaults and search ranges are in `train_model.py` (`model_zoo`).

## Run the app

```bash
python app.py        # open http://127.0.0.1:5000
```

## Test that it works

```bash
python predict.py --info        # which model is loaded, its test metrics, feature order
python predict.py --example     # one smoke-test prediction (mid-range inputs, not a real patient)
python -m pytest tests -q       # automated pipeline + app test
```

The automated test builds a small **fake** DHS-shaped dataset in a temporary folder to prove the code runs end to end. It touches none of your real folders and says nothing about malaria. Never quote numbers from it.

Manual checks: submit the form with valid values (you should get a score and advice), with an age outside 6-59 (you should get a field error), and with empty fields. Toggle dark mode and resize the window to phone width.

## Model evaluation results

Trained on NMIS 2021 (microscopy result as target): 10,655 children aged 6-59 months, 21.3% positive.
Four models were compared and **Logistic Regression** was selected on the validation set.

| Test set (2,125 children) | Value |
|---|---|
| ROC-AUC | 0.728 |
| PR-AUC | 0.364 |
| Recall | 0.907 |
| Precision | 0.290 |
| Specificity | 0.401 |
| F1 | 0.439 |
| Accuracy | 0.508 |

The model catches most positive children but raises many false alarms: fewer than 1 in 3 flagged children had malaria.
It is not a substitute for an RDT or microscopy. Full report: `reports/model_evaluation.txt`.

How to read it:
- **Recall** is the share of truly positive children the model flags. Missed cases (false negatives) are the dangerous error. The decision threshold is picked on the validation set to reach `TARGET_RECALL`; recall on the test set can come out lower.
- **ROC-AUC** 0.5 is guessing. If the test ROC-AUC is below `WEAK_AUC` (0.65), the site shows a "weak model" warning.
- **Accuracy** is reported but is not the headline: if 77% of children are negative, always answering "negative" is 77% accurate and useless.
- Scores are **not calibrated probabilities** (class weighting inflates them).

## Screenshots

Create `static/images/` screenshots and link them here:

1. Run the app, open each page in light and dark mode.
2. Save as `static/images/home.png`, `predict.png`, `dashboard.png`.
3. Add `![Home](static/images/home.png)` etc. below.

## Deployment

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md): Render (free web service), Hugging Face Spaces, Streamlit Community Cloud, with current free-tier limits and why you should check them yourself.

## Limitations and ethics

- One survey, one year, children 6-59 months. No external validation. It may not hold for other years, regions, adults or clinic patients.
- Questionnaire answers separate malaria from non-malaria only modestly; expect a modest ROC-AUC.
- Survey weights and the complex survey design are not used in the headline metrics.
- Class imbalance is handled with class weights, not resampling.
- Clusters are kept whole across splits, but there is no spatial or temporal validation.
- The website stores nothing. Do not add logging of user answers without a proper privacy and consent plan.
- Respect the DHS data-use terms: do not publish the data. Check whether publishing a model derived from it is allowed under the terms you accepted.

## Future improvements

Calibrated probabilities; survey-weighted evaluation; combining NMIS 2021 with NDHS 2018 and testing across surveys; geospatial covariates (rainfall, temperature, vegetation); SHAP explanations; XGBoost/LightGBM; a proper external-validation study.

## Acknowledgements and licence

Survey data: National Malaria Elimination Programme, National Population Commission and partners, distributed by The DHS Program (ICF). Cite the survey report and the DHS Program in any write-up. Code licence: choose one (for example MIT) and add a `LICENSE` file before publishing.
