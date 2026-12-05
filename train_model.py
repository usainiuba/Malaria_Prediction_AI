#!/usr/bin/env python3
"""
train_model.py - STEP 2 of the pipeline.

    python train_model.py            # train with sensible defaults
    python train_model.py --tune     # also run a randomized hyper-parameter search

What it does
  1. Loads dataset/processed/malaria_children.csv (made by prepare_data.py)
  2. Splits children into TRAIN / VALIDATION / TEST (stratified, and grouped by survey
     cluster so children from the same cluster never appear on both sides -> no leakage)
  3. Trains several models, compares them on the VALIDATION set, picks the best by ROC-AUC
  4. Chooses the decision threshold on the validation set so recall >= TARGET_RECALL
  5. Evaluates ONCE on the untouched TEST set and saves model, config, metrics and plots

Every number written to reports/ and shown on the dashboard comes from this script.
"""
import argparse
import datetime as dt
import json
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as cfg

NAVY, TEAL, GREEN, RED, GREY = "#102A43", "#0D9488", "#22C55E", "#DC2626", "#64748B"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data():
    if not cfg.PROCESSED_CSV.exists() or not cfg.FEATURE_MANIFEST.exists():
        sys.exit("ERROR: processed dataset not found. Run `python prepare_data.py` first.")
    manifest = json.loads(cfg.FEATURE_MANIFEST.read_text(encoding="utf-8"))
    df = pd.read_csv(cfg.PROCESSED_CSV)
    feats = manifest["features"]
    names = [f["name"] for f in feats]
    for f in feats:
        if f["type"] == "categorical":
            df[f["name"]] = df[f["name"]].astype(object)
    df = df.dropna(subset=[manifest["target"]]).reset_index(drop=True)
    return df, manifest, feats, names


def make_splits(y, groups, seed):
    """~64% train / ~16% validation / 20% test, stratified AND grouped by cluster."""
    idx = np.arange(len(y))
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval, test = next(outer.split(idx, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr, va = next(inner.split(trainval, y[trainval], groups[trainval]))
    train, val = trainval[tr], trainval[va]
    for a, b, nm in ((train, val, "train/val"), (train, test, "train/test"), (val, test, "val/test")):
        assert not set(groups[a]) & set(groups[b]), f"cluster leakage between {nm}"
    return train, val, test


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def make_preprocessor(feats):
    num = [f["name"] for f in feats if f["type"] == "numeric"]
    cat = [f["name"] for f in feats if f["type"] == "categorical"]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(parts)


def model_zoo(seed):
    """name -> (estimator, search space for --tune)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            {"clf__C": loguniform(1e-3, 1e2)}),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight="balanced", random_state=seed),
            {"clf__max_depth": randint(2, 10), "clf__min_samples_leaf": randint(5, 80)}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=seed),
            {"clf__n_estimators": randint(150, 500), "clf__min_samples_leaf": randint(3, 40),
             "clf__max_depth": randint(3, 16)}),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                           class_weight="balanced", random_state=seed),
            {"clf__learning_rate": loguniform(0.01, 0.3), "clf__max_iter": randint(80, 400),
             "clf__max_depth": randint(2, 6), "clf__l2_regularization": loguniform(1e-3, 10)}),
    }


def fit_one(name, est, space, feats, X, y, g, w, tune, seed):
    pipe = Pipeline([("prep", make_preprocessor(feats)), ("clf", est)])
    fit_params = {"clf__sample_weight": w} if w is not None else {}
    if tune:
        search = RandomizedSearchCV(
            pipe, space, n_iter=cfg.TUNE_ITER, scoring="roc_auc", random_state=seed, n_jobs=-1,
            cv=StratifiedGroupKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=seed), refit=True)
        search.fit(X, y, groups=g, **fit_params)
        print(f"    best CV ROC-AUC {search.best_score_:.3f}  params {search.best_params_}")
        return search.best_estimator_, {k.replace("clf__", ""): _native(v) for k, v in search.best_params_.items()}
    pipe.fit(X, y, **fit_params)
    return pipe, {}


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _native(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def choose_threshold(y, score, target_recall):
    """Highest threshold whose recall on this data is >= target_recall."""
    fpr, tpr, thr = roc_curve(y, score)
    ok = np.where(tpr >= target_recall)[0]
    i = ok[0]
    t = float(thr[i])
    if not np.isfinite(t):
        t = float(np.nextafter(score.max(), 1))
    return t


def evaluate(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else 0.0
    m = {
        "threshold": float(thr),
        "accuracy": div(tp + tn, len(y)),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "false_negative_rate": div(fn, fn + tp),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, np.clip(score, 0, 1))),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)), "n_positive": int(y.sum()),
    }
    return m, pred


# ----------------------------------------------------------------------------
# Plots (all drawn from real results)
# ----------------------------------------------------------------------------
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25)


def plot_all(y_test, score, pred, metrics, importance, comparison, class_counts):
    cfg.VIS_DIR.mkdir(parents=True, exist_ok=True)
    # confusion matrix
    c = metrics["confusion"]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else NAVY)
    ax.set_xticks([0, 1], ["Predicted\nnegative", "Predicted\npositive"])
    ax.set_yticks([0, 1], ["Actually\nnegative", "Actually\npositive"])
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout(); fig.savefig(cfg.VIS_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)
    # ROC
    fpr, tpr, _ = roc_curve(y_test, score)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot(fpr, tpr, color=TEAL, lw=2, label=f"Model (AUC {metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Random guessing")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curve (test set)"); ax.legend(loc="lower right"); _style(ax)
    fig.tight_layout(); fig.savefig(cfg.VIS_DIR / "roc_curve.png", dpi=150); plt.close(fig)
    # PR
    p, r, _ = precision_recall_curve(y_test, score)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot(r, p, color=NAVY, lw=2, label=f"Model (AP {metrics['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), ls="--", color=GREY, label=f"Prevalence {y_test.mean():.2f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curve (test set)")
    ax.legend(); _style(ax)
    fig.tight_layout(); fig.savefig(cfg.VIS_DIR / "pr_curve.png", dpi=150); plt.close(fig)
    # importance
    imp = sorted(importance, key=lambda d: d["importance"])
    fig, ax = plt.subplots(figsize=(6, 0.55 * len(imp) + 1.4))
    ax.barh([d["label"] for d in imp], [d["importance"] for d in imp],
            xerr=[d["std"] for d in imp], color=TEAL)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled"); ax.set_title("Permutation importance (test set)")
    ax.axvline(0, color=GREY, lw=1); _style(ax)
    fig.tight_layout(); fig.savefig(cfg.VIS_DIR / "feature_importance.png", dpi=150); plt.close(fig)
    # model comparison
    names = [d["name"] for d in comparison]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(names, [d["val"]["roc_auc"] for d in comparison], color=[GREEN if d["selected"] else TEAL for d in comparison])
    ax.axhline(0.5, ls="--", color=GREY); ax.set_ylim(0.4, max(0.8, max(d["val"]["roc_auc"] for d in comparison) + 0.05))
    ax.set_ylabel("Validation ROC-AUC"); ax.set_title("Model comparison (dashed = random guessing)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); _style(ax)
    fig.tight_layout(); fig.savefig(cfg.VIS_DIR / "model_comparison.png", dpi=150); plt.close(fig)
    # class distribution
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.bar(["Negative", "Positive"], [class_counts["negative"], class_counts["positive"]], color=[TEAL, RED])
    ax.set_ylabel("Children"); ax.set_title("Class distribution (all data)"); _style(ax)
    fig.tight_layout(); fig.savefig(cfg.VIS_DIR / "class_distribution.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="randomized hyper-parameter search (slower)")
    args = ap.parse_args()
    seed = cfg.RANDOM_SEED
    np.random.seed(seed)
    warnings.filterwarnings("ignore", category=UserWarning)

    df, manifest, feats, names = load_data()
    tgt = manifest["target"]
    X, y = df[names], df[tgt].values.astype(int)
    g = df["cluster"].values
    w = df["weight"].values if cfg.USE_SURVEY_WEIGHTS else None
    if y.sum() < 20 or (len(y) - y.sum()) < 20:
        sys.exit("ERROR: too few examples of one class to train a model.")

    train, val, test = make_splits(y, g, seed)
    print(f"Rows {len(df):,} | positive rate {y.mean():.1%} | clusters {len(set(g)):,}")
    print(f"Split: train {len(train):,} | validation {len(val):,} | test {len(test):,} (grouped by cluster)")
    for nm, ix in (("train", train), ("val", val), ("test", test)):
        print(f"  {nm:<5} positive rate {y[ix].mean():.1%}")

    results, fitted = [], {}
    print("\nTraining models" + (" with hyper-parameter search" if args.tune else "") + " ...")
    for name, (est, space) in model_zoo(seed).items():
        print(f"  {name}")
        pipe, best_params = fit_one(name, est, space, feats, X.iloc[train], y[train], g[train],
                                    w[train] if w is not None else None, args.tune, seed)
        s_val = pipe.predict_proba(X.iloc[val])[:, 1]
        thr = choose_threshold(y[val], s_val, cfg.TARGET_RECALL)
        mv, _ = evaluate(y[val], s_val, thr)
        results.append({"name": name, "val": mv, "params": best_params, "selected": False})
        fitted[name] = (pipe, thr)
        print(f"    validation ROC-AUC {mv['roc_auc']:.3f} | PR-AUC {mv['pr_auc']:.3f} | "
              f"recall {mv['recall']:.3f} | precision {mv['precision']:.3f}")

    best = max(results, key=lambda d: (d["val"]["roc_auc"], d["val"]["pr_auc"]))
    best["selected"] = True
    pipe, thr = fitted[best["name"]]
    print(f"\nBest model on validation ROC-AUC: {best['name']}")

    # ---- final, one-time test evaluation
    s_test = pipe.predict_proba(X.iloc[test])[:, 1]
    mt, pred = evaluate(y[test], s_test, thr)
    report_txt = classification_report(y[test], pred, target_names=["Negative", "Positive"], zero_division=0)
    prev = float(y[test].mean())
    baseline = {"majority_class_accuracy": float(max(prev, 1 - prev)),
                "predict_all_positive": {"recall": 1.0, "precision": prev}}

    pi = permutation_importance(pipe, X.iloc[test], y[test], scoring="roc_auc", n_repeats=10,
                                random_state=seed, n_jobs=1)
    label_of = {f["name"]: f["label"] for f in feats}
    importance = [{"feature": n, "label": label_of[n], "importance": float(m), "std": float(s)}
                  for n, m, s in zip(names, pi.importances_mean, pi.importances_std)]
    importance.sort(key=lambda d: -d["importance"])

    weak = mt["roc_auc"] < cfg.WEAK_AUC
    cc = {"negative": int((y == 0).sum()), "positive": int((y == 1).sum())}

    metrics = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": seed, "tuned": bool(args.tune),
        "split": {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test)),
                  "method": "StratifiedGroupKFold by survey cluster"},
        "class_counts": cc,
        "models": results, "best_model": best["name"],
        "target_recall": cfg.TARGET_RECALL, "threshold": thr,
        "test": mt, "baseline": baseline, "classification_report": report_txt,
        "feature_importance": importance,
        "weak_model": bool(weak), "weak_auc_cutoff": cfg.WEAK_AUC,
        "uses_survey_weights": bool(cfg.USE_SURVEY_WEIGHTS),
    }
    model_cfg = {
        "created_at": metrics["created_at"], "sklearn_version": sklearn.__version__,
        "country": cfg.COUNTRY, "survey_name": cfg.SURVEY_NAME,
        "target": {"name": tgt, "source": manifest["target_source"]},
        "features": feats, "best_model": best["name"], "threshold": thr,
        "target_recall": cfg.TARGET_RECALL, "weak_model": bool(weak),
        "test_roc_auc": mt["roc_auc"], "test_recall": mt["recall"],
        "training_rows": int(len(df)),
    }

    cfg.MODELS_DIR.mkdir(exist_ok=True)
    cfg.REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, cfg.MODEL_FILE)
    cfg.MODEL_CONFIG.write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")
    cfg.METRICS_JSON.write_text(json.dumps(metrics, indent=2, default=_native), encoding="utf-8")
    plot_all(y[test], s_test, pred, mt, importance, results, cc)
    write_text_report(metrics, feats)

    c = mt["confusion"]
    print("\n" + "=" * 60)
    print(f"TEST SET RESULTS ({best['name']}, threshold {thr:.3f})")
    print(f"  ROC-AUC {mt['roc_auc']:.3f} | PR-AUC {mt['pr_auc']:.3f}")
    print(f"  Recall {mt['recall']:.3f} | Precision {mt['precision']:.3f} | Specificity {mt['specificity']:.3f} | F1 {mt['f1']:.3f}")
    print(f"  Missed cases (false negatives): {c['fn']} of {c['fn'] + c['tp']} positives")
    print(f"  Always-predict-negative accuracy would be {baseline['majority_class_accuracy']:.3f} - accuracy alone is not informative.")
    if weak:
        print(f"  WARNING: ROC-AUC below {cfg.WEAK_AUC}. The model is only weakly better than guessing;")
        print("           the website will show a prominent warning. Do not present it as a diagnostic tool.")
    print(f"\nSaved: {cfg.MODEL_FILE}\n       {cfg.MODEL_CONFIG}\n       {cfg.METRICS_JSON}\n       {cfg.EVALUATION_TXT}")
    print("Next step:  python app.py")


def write_text_report(m, feats):
    t, c = m["test"], m["test"]["confusion"]
    L = ["MODEL EVALUATION REPORT (generated by train_model.py)", "=" * 60,
         f"Created: {m['created_at']}   Seed: {m['seed']}   Hyper-parameter search: {m['tuned']}",
         f"Split: {m['split']['train']:,} train / {m['split']['validation']:,} validation / {m['split']['test']:,} test ({m['split']['method']})",
         f"Features: {', '.join(f['name'] for f in feats)}", "",
         "MODEL COMPARISON (validation set)", "-" * 60,
         f"{'Model':<22}{'ROC-AUC':>9}{'PR-AUC':>9}{'Recall':>9}{'Precision':>11}"]
    for d in m["models"]:
        v = d["val"]
        L.append(f"{d['name'] + (' *' if d['selected'] else ''):<22}{v['roc_auc']:>9.3f}{v['pr_auc']:>9.3f}{v['recall']:>9.3f}{v['precision']:>11.3f}")
    L += ["(* = selected)", "",
          f"FINAL TEST RESULTS - {m['best_model']}", "-" * 60,
          f"Decision threshold (chosen on validation for recall >= {m['target_recall']}): {m['threshold']:.4f}",
          f"Accuracy {t['accuracy']:.3f} | Precision {t['precision']:.3f} | Recall {t['recall']:.3f} | "
          f"Specificity {t['specificity']:.3f} | F1 {t['f1']:.3f}",
          f"ROC-AUC {t['roc_auc']:.3f} | PR-AUC {t['pr_auc']:.3f} | Brier {t['brier']:.3f}",
          f"Confusion matrix: TN {c['tn']}  FP {c['fp']}  FN {c['fn']}  TP {c['tp']}",
          f"False negatives (missed malaria cases): {c['fn']} ({t['false_negative_rate']:.1%} of positives)", "",
          f"Majority-class baseline accuracy: {m['baseline']['majority_class_accuracy']:.3f}  (accuracy alone is misleading)", "",
          "CLASSIFICATION REPORT (test set)", m["classification_report"],
          "PERMUTATION IMPORTANCE (drop in test ROC-AUC)", "-" * 60]
    L += [f"{d['label']:<36}{d['importance']:>8.4f} +/- {d['std']:.4f}" for d in m["feature_importance"]]
    if m["weak_model"]:
        L += ["", f"!! WEAK MODEL: test ROC-AUC {t['roc_auc']:.3f} < {m['weak_auc_cutoff']}. Not suitable for any real use."]
    cfg.EVALUATION_TXT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
