# MalariaScan AI

Testing is the right way to confirm malaria, but a test is not always close by. I wanted to see how much simple information (age, fever, where the child lives, household wealth, mosquito net use) can say about a child's malaria result.

The short answer: it helps with screening, but only modestly.

**Please note:** this is not a medical tool. It cannot diagnose malaria. Use a rapid test (RDT) or microscopy, and see a health worker.

## Screenshots

![Home page](docs/malaria-home.png)

![Risk check form](docs/malaria-predict.png)

## What I found

I used the Nigeria Malaria Indicator Survey 2021: 10,655 children aged 6 to 59 months, of whom 21.3% tested positive by microscopy. I compared four models and picked Logistic Regression using the validation set.

On 2,125 children kept aside for testing:

- ROC-AUC: 0.728
- Recall: 0.907
- Precision: 0.290
- Accuracy: 0.508

It finds about 9 in 10 positive children, but fewer than 1 in 3 of those it flags actually have malaria. Household wealth and state mattered most.

![ROC curve](reports/visualizations/roc_curve.png)

![Feature importance](reports/visualizations/feature_importance.png)

## How it works

1. `prepare_data.py` turns the raw survey files into a clean table.
2. `train_model.py` trains and compares the models, keeping each survey cluster on one side of the split.
3. `app.py` runs the website. The form is built from the saved model, and out-of-range answers are rejected.

## Run it on your computer

The survey data is not included because DHS does not allow sharing it. Request *Nigeria MIS 2021* from the DHS Program, download the PR and KR files in Stata format, and put them in `dataset/raw/`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py
python train_model.py
python app.py
```

Then open http://127.0.0.1:5000

To run the tests: `python -m pytest tests -q`. They use made-up data only to check that the code runs.

## Built with

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Flask, HTML, CSS, JavaScript and Chart.js.

## Limitations

One survey, one year, young children only, and no outside validation. Scores are not true probabilities.

## More

[Dataset setup](dataset/README.md) · [Full evaluation](reports/model_evaluation.txt) · [Deployment](docs/DEPLOYMENT.md)

Data: National Malaria Elimination Programme, National Population Commission and partners, distributed by The DHS Program (ICF).
