#!/usr/bin/env python3
"""
predict.py - loads the trained model and turns form input into a result.

Used by app.py, and runnable on its own as a quick test:

    python predict.py --example      # runs one prediction with example inputs (smoke test only)
    python predict.py --info         # shows which model is loaded and its test metrics
"""
import argparse
import json
import math

import joblib
import pandas as pd

import config as cfg


class ModelNotReady(RuntimeError):
    """Raised when the model files do not exist yet (train first)."""


class Predictor:
    def __init__(self):
        if not cfg.MODEL_FILE.exists() or not cfg.MODEL_CONFIG.exists():
            raise ModelNotReady("Model files not found. Run: python prepare_data.py  then  python train_model.py")
        self.config = json.loads(cfg.MODEL_CONFIG.read_text(encoding="utf-8"))
        self.model = joblib.load(cfg.MODEL_FILE)
        self.features = self.config["features"]
        self.names = [f["name"] for f in self.features]       # EXACT training order
        self.threshold = float(self.config["threshold"])
        self.weak = bool(self.config.get("weak_model"))

    # ------------------------------------------------------------------
    def validate(self, payload):
        """Return (clean_values, errors). Rejects anything the model was not trained on."""
        clean, errors = {}, {}
        payload = payload or {}
        for f in self.features:
            n, raw = f["name"], payload.get(f["name"])
            if raw is None or str(raw).strip() == "":
                errors[n] = "This field is required."
                continue
            if f["type"] == "numeric":
                try:
                    v = float(raw)
                    if math.isnan(v) or math.isinf(v):
                        raise ValueError
                except (TypeError, ValueError):
                    errors[n] = "Enter a valid number."
                    continue
                if not f["min"] <= v <= f["max"]:
                    errors[n] = (f"Must be between {f['min']:g} and {f['max']:g}. "
                                 "The model was only trained on values in this range.")
                    continue
                clean[n] = v
            else:
                v = str(raw)
                if v not in f["options"]:
                    errors[n] = "Choose one of the listed options."
                    continue
                clean[n] = v
        unknown = [k for k in payload if k not in self.names]
        if unknown:
            errors["_unknown"] = f"Unexpected fields: {', '.join(unknown)}"
        return clean, errors

    # ------------------------------------------------------------------
    def predict(self, payload):
        clean, errors = self.validate(payload)
        if errors:
            return {"ok": False, "errors": errors}
        row = pd.DataFrame([clean], columns=self.names)
        for f in self.features:
            if f["type"] == "categorical":
                row[f["name"]] = row[f["name"]].astype(object)
        score = float(self.model.predict_proba(row)[0, 1])
        flagged = score >= self.threshold
        return {
            "ok": True,
            "flagged": bool(flagged),
            "score": score,
            "threshold": self.threshold,
            "headline": ("Higher malaria risk score - please get tested" if flagged
                         else "Lower malaria risk score - malaria is not ruled out"),
            "message": (
                "The model's score for these answers is above its screening threshold. This does NOT confirm malaria. "
                "Visit a health facility for a rapid diagnostic test (RDT) or microscopy."
                if flagged else
                "The score is below the screening threshold, but a low score does NOT rule out malaria. "
                "If the child has fever or seems unwell, get tested at a health facility without delay."),
            "danger_signs": ("Go to a health facility IMMEDIATELY if the child has convulsions, cannot drink or "
                             "breastfeed, vomits everything, is unusually sleepy or hard to wake, or has trouble breathing."),
            "weak_model": self.weak,
            "model": self.config["best_model"],
            "test_roc_auc": self.config.get("test_roc_auc"),
            "test_recall": self.config.get("test_recall"),
        }


def _example_payload(p):
    """Mid-range example inputs - ONLY to prove the plumbing works."""
    out = {}
    for f in p.features:
        out[f["name"]] = (round((f["min"] + f["max"]) / 2) if f["type"] == "numeric" else f["options"][0])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", action="store_true")
    ap.add_argument("--info", action="store_true")
    a = ap.parse_args()
    try:
        pred = Predictor()
    except ModelNotReady as e:
        raise SystemExit(f"ERROR: {e}")
    if a.info or not a.example:
        c = pred.config
        print(f"Model: {c['best_model']} | trained {c['created_at']} on {c['training_rows']:,} rows ({c['survey_name']})")
        print(f"Test ROC-AUC {c['test_roc_auc']:.3f} | test recall {c['test_recall']:.3f} | threshold {pred.threshold:.3f}")
        print("Features (in order):", pred.names)
        if pred.weak:
            print("WARNING: flagged as a weak model.")
    if a.example:
        payload = _example_payload(pred)
        print("Example input (smoke test - not a real patient):", payload)
        print(json.dumps(pred.predict(payload), indent=2))
