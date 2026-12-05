"""
config.py - the ONE place to change settings.

Everything that depends on the dataset (variable names, which features to use,
which result to predict) lives here, so you can tune the project without
touching the training or web code.

Variable names below follow the DHS Program recode conventions (PR = Household
Member Recode, KR = Children's Recode). They are written from the DHS naming
scheme and MUST be checked against the Recode Manual that comes with your
download. Run `python prepare_data.py --list-columns` to see what your files
really contain. If a name is wrong, fix it here - nothing else needs to change.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Folders  (MALARIA_BASE_DIR lets the automated tests use a temporary folder)
# ----------------------------------------------------------------------------
BASE_DIR = Path(os.environ.get("MALARIA_BASE_DIR", Path(__file__).resolve().parent))
DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"              # <-- put the downloaded DHS .DTA / .zip files here
PROCESSED_DIR = DATASET_DIR / "processed"  # prepare_data.py writes here
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
VIS_DIR = REPORTS_DIR / "visualizations"

PROCESSED_CSV = PROCESSED_DIR / "malaria_children.csv"
FEATURE_MANIFEST = PROCESSED_DIR / "feature_manifest.json"
DATASET_SUMMARY = REPORTS_DIR / "dataset_summary.json"
VARIABLE_CHECK = REPORTS_DIR / "variable_check.txt"

MODEL_FILE = MODELS_DIR / "malaria_model.joblib"
MODEL_CONFIG = MODELS_DIR / "model_config.json"
METRICS_JSON = REPORTS_DIR / "metrics.json"
EVALUATION_TXT = REPORTS_DIR / "model_evaluation.txt"

RANDOM_SEED = 42

# ----------------------------------------------------------------------------
# Labels shown on the website (YOU set these - they are not detected from files)
# ----------------------------------------------------------------------------
COUNTRY = "Nigeria"
SURVEY_NAME = "Nigeria Malaria Indicator Survey 2021 (DHS Program)"

# ----------------------------------------------------------------------------
# Raw files. Leave as None to auto-detect. DHS file names look like NGPR81FL.DTA:
# characters 3-4 are the file type (PR or KR).
# ----------------------------------------------------------------------------
PR_FILE = None   # e.g. "NGPR81FL.DTA"
KR_FILE = None   # e.g. "NGKR81FL.DTA"  (optional, only needed for the fever feature)

# ----------------------------------------------------------------------------
# DHS variable names (lower-case). KEY = our name, VALUE = DHS variable name.
# ----------------------------------------------------------------------------
PR_VARS = {
    "cluster": "hv001",        # cluster number (used to keep children of one cluster together when splitting)
    "household": "hv002",      # household number
    "line": "hvidx",           # line number of the person in the household
    "weight": "hv005",         # sample weight (x 1,000,000)
    "age_months": "hc1",       # child's age in months
    "sex": "hv104",            # sex of household member
    "residence": "hv025",      # urban / rural
    "region": "hv024",         # state / region
    "wealth": "hv270",         # wealth index quintile
    "net_use": "hml12",        # type of mosquito net slept under last night
    "microscopy": "hml32",     # final malaria result from blood smear (microscopy)
    "rdt": "hml35",            # malaria rapid diagnostic test result
    "hemoglobin": "hc53",      # hemoglobin g/dl (only used if INCLUDE_HEMOGLOBIN = True)
}
KR_VARS = {
    "cluster": "v001",
    "household": "v002",
    "line": "b16",             # child's line number in the household (links KR to PR)
    "fever": "h22",            # had fever in the last two weeks
}

# ----------------------------------------------------------------------------
# What are we predicting?
# ----------------------------------------------------------------------------
# "microscopy" (laboratory gold standard, recommended) or "rdt".
TARGET_SOURCE = "microscopy"
TARGET_NAME = "malaria_positive"
# Raw DHS codes accepted for the target. Anything else (indeterminate, not tested...) is dropped.
TARGET_POSITIVE_CODE = 1
TARGET_NEGATIVE_CODE = 0

# Only children in this age range (months) were tested in the survey.
AGE_RANGE = (6, 59)

# Hemoglobin is a laboratory measurement. Someone using the website would need a blood test
# result before using the model, so it is OFF by default. Set True to experiment.
INCLUDE_HEMOGLOBIN = False

# ----------------------------------------------------------------------------
# Features. 'source' says which file the variable comes from.
# Order here = order of the web form.  A feature whose variable is missing from the
# files is skipped with a warning (the form and model adapt automatically).
# ----------------------------------------------------------------------------
FEATURES = [
    {"name": "age_months", "source": "PR", "type": "numeric", "label": "Child's age (months)",
     "help": "The survey tested children aged 6 to 59 months only.", "step": 1},
    {"name": "sex", "source": "PR", "type": "categorical", "label": "Sex of child", "help": ""},
    {"name": "fever", "source": "KR", "type": "categorical", "label": "Fever in the last 2 weeks",
     "help": "Did the child have a fever at any time in the last two weeks?"},
    {"name": "residence", "source": "PR", "type": "categorical", "label": "Place of residence", "help": ""},
    {"name": "region", "source": "PR", "type": "categorical", "label": "State / region", "help": ""},
    {"name": "wealth", "source": "PR", "type": "categorical", "label": "Household wealth quintile",
     "help": "Wealth group of the household (poorest to richest)."},
    {"name": "net_use", "source": "PR", "type": "categorical", "label": "Mosquito net use last night",
     "help": "What type of mosquito net, if any, did the child sleep under last night?"},
    {"name": "hemoglobin", "source": "PR", "type": "numeric", "label": "Hemoglobin (g/dL)",
     "help": "Requires a blood test.", "step": 0.1, "optional_flag": "INCLUDE_HEMOGLOBIN"},
]

# ----------------------------------------------------------------------------
# Training settings
# ----------------------------------------------------------------------------
# Missing a malaria case is the dangerous error, so the decision threshold is chosen on the
# VALIDATION set to reach at least this recall (sensitivity). Lowering it gives fewer false
# alarms but misses more cases.
TARGET_RECALL = 0.80

# If the final TEST ROC-AUC is below this, the app shows a prominent "weak model" warning.
# 0.5 = random guessing. This cut-off is a judgement call; change it if you disagree.
WEAK_AUC = 0.65

# Use DHS survey weights while fitting? (Metrics stay unweighted either way.)
USE_SURVEY_WEIGHTS = False

# Hyper-parameter search (python train_model.py --tune)
TUNE_ITER = 20
CV_FOLDS = 5
