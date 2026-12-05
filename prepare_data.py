#!/usr/bin/env python3
"""
prepare_data.py - STEP 1 of the pipeline.

Reads the raw DHS Stata files you placed in dataset/raw/ and creates ONE clean CSV
(dataset/processed/malaria_children.csv) with one row per tested child.

    python prepare_data.py                 # build the processed dataset
    python prepare_data.py --list-columns  # show every variable name + label in your files
    python prepare_data.py --list-columns hml   # ...only those containing "hml"

Nothing is invented: if a required variable is missing the script stops and tells you
exactly what to fix in config.py.
"""
import argparse
import json
import sys
import zipfile
import warnings

import numpy as np
import pandas as pd

import config as cfg


# ----------------------------------------------------------------------------
# Finding and reading files
# ----------------------------------------------------------------------------
def unzip_if_needed():
    """DHS downloads are .zip files. Extract any that have not been extracted yet."""
    for z in cfg.RAW_DIR.glob("*.zip"):
        target = cfg.RAW_DIR / z.stem
        if not target.exists():
            print(f"Extracting {z.name} ...")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)


def find_file(kind, override):
    """Return the Path of the PR or KR .dta file, or None."""
    if override:
        hits = [p for p in cfg.RAW_DIR.rglob("*") if p.name.lower() == override.lower()]
        if not hits:
            sys.exit(f"ERROR: config says {kind}_FILE = '{override}' but it was not found under {cfg.RAW_DIR}")
        return hits[0]
    hits = sorted(
        p for p in cfg.RAW_DIR.rglob("*")
        if p.suffix.lower() == ".dta" and len(p.stem) >= 4 and p.stem[2:4].upper() == kind
    )
    if len(hits) > 1:
        print(f"WARNING: several {kind} files found, using {hits[0].name}. Set {kind}_FILE in config.py to choose.")
    return hits[0] if hits else None


def stata_header(path):
    """Return {lower-case name: (real name, label)} without loading the data."""
    with pd.read_stata(path, iterator=True, convert_categoricals=False) as reader:
        labels = reader.variable_labels()
    return {name.lower(): (name, lab) for name, lab in labels.items()}


def read_columns(path, wanted_vars, categorical_vars):
    """
    Read only the wanted variables (DHS files have thousands).
    Returns (raw_codes_df, {var: {code: label}}) with columns named in lower case.
    """
    header = stata_header(path)
    real = [header[v.lower()][0] for v in wanted_vars if v.lower() in header]
    raw =pd.read_stata(path, columns=real, convert_categoricals=False)
    raw.columns = [c.lower() for c in raw.columns]

    labels = {}
    cat_real = [header[v.lower()][0] for v in categorical_vars if v.lower() in header]
    if cat_real:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lab = pd.read_stata(path, columns=cat_real, convert_categoricals=True)
            lab.columns = [c.lower() for c in lab.columns]
            for col in lab.columns:
                pairs = pd.DataFrame({"code": raw[col], "label": lab[col].astype(object)}).dropna().drop_duplicates()
                labels[col] = {_clean_code(c): str(l).strip() for c, l in zip(pairs["code"], pairs["label"])}
        except Exception as exc:  # labels are nice-to-have; codes still work
            print(f"WARNING: could not read value labels ({exc}). Category names will be raw codes.")
    return raw, labels


def _clean_code(x):
    try:
        f = float(x)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return x


# ----------------------------------------------------------------------------
# --list-columns helper
# ----------------------------------------------------------------------------
def list_columns(filter_text):
    unzip_if_needed()
    for kind in ("PR", "KR"):
        path = find_file(kind, getattr(cfg, f"{kind}_FILE"))
        if path is None:
            print(f"[{kind}] no file found in {cfg.RAW_DIR}")
            continue
        header = stata_header(path)
        print(f"\n[{kind}] {path.name} - {len(header)} variables")
        for low, (_, label) in header.items():
            if not filter_text or filter_text.lower() in low or filter_text.lower() in str(label).lower():
                print(f"  {low:<14} {label}")


# ----------------------------------------------------------------------------
# Main build
# ----------------------------------------------------------------------------
def active_features():
    out = []
    for f in cfg.FEATURES:
        flag = f.get("optional_flag")
        if flag and not getattr(cfg, flag):
            continue
        out.append(f)
    return out


def build():
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    unzip_if_needed()

    pr_path = find_file("PR", cfg.PR_FILE)
    if pr_path is None:
        sys.exit(
            f"ERROR: no PR (Household Member Recode) .DTA file found in {cfg.RAW_DIR}\n"
            "Download it from the DHS Program (see dataset/README.md) and put it there."
        )
    kr_path = find_file("KR", cfg.KR_FILE)
    print(f"PR file: {pr_path.name}")
    print(f"KR file: {kr_path.name if kr_path else '(none - fever feature will be skipped)'}")

    feats = active_features()
    report = [f"Variable check - PR file {pr_path.name}"]

    # ---- PR variables we need
    pr_header = stata_header(pr_path)
    needed_keys = {"cluster", "household", "line", "weight", "age_months", cfg.TARGET_SOURCE}
    needed_keys |= {f["name"] for f in feats if f["source"] == "PR"}
    missing_required, pr_wanted = [], {}
    for key in sorted(needed_keys):
        var = cfg.PR_VARS.get(key)
        if var is None or var.lower() not in pr_header:
            (missing_required if key in {"cluster", "age_months", cfg.TARGET_SOURCE} else []).append((key, var))
            report.append(f"  MISSING  {key:<12} -> {var}")
        else:
            pr_wanted[key] = var.lower()
            report.append(f"  ok       {key:<12} -> {var}  ({pr_header[var.lower()][1]})")
    if missing_required:
        cfg.VARIABLE_CHECK.write_text("\n".join(report), encoding="utf-8")
        names = ", ".join(f"{k} ({v})" for k, v in missing_required)
        sys.exit(
            f"ERROR: required variables not found in the PR file: {names}\n"
            "Run `python prepare_data.py --list-columns` to see the real names, then fix PR_VARS in config.py."
        )

    cat_keys = [f["name"] for f in feats if f["source"] == "PR" and f["type"] == "categorical" and f["name"] in pr_wanted]
    cat_vars = [pr_wanted[k] for k in cat_keys] + [pr_wanted[cfg.TARGET_SOURCE]]
    raw, labels = read_columns(pr_path, list(pr_wanted.values()), cat_vars)
    inv = {v: k for k, v in pr_wanted.items()}
    raw = raw.rename(columns=inv)
    labels = {inv[v]: m for v, m in labels.items() if v in inv}
    n0 = len(raw)

    # ---- children aged 6-59 months with a usable test result
    raw = raw[raw["age_months"].between(*cfg.AGE_RANGE)]
    n_age = len(raw)
    tcol = raw[cfg.TARGET_SOURCE].map(_clean_code)
    raw = raw[tcol.isin([cfg.TARGET_POSITIVE_CODE, cfg.TARGET_NEGATIVE_CODE])].copy()
    raw[cfg.TARGET_NAME] = (raw[cfg.TARGET_SOURCE].map(_clean_code) == cfg.TARGET_POSITIVE_CODE).astype(int)
    print(f"PR rows: {n0:,} -> aged {cfg.AGE_RANGE[0]}-{cfg.AGE_RANGE[1]} months: {n_age:,} -> with valid {cfg.TARGET_SOURCE} result: {len(raw):,}")
    if len(raw) == 0:
        sys.exit("ERROR: no usable rows after filtering. Check TARGET_SOURCE / TARGET codes / AGE_RANGE in config.py.")

    # Safety check: does the code we call 'positive' really have a positive label?
    tl = labels.get(cfg.TARGET_SOURCE, {})
    if tl:
        pos_lab = str(tl.get(cfg.TARGET_POSITIVE_CODE, "")).lower()
        neg_lab = str(tl.get(cfg.TARGET_NEGATIVE_CODE, "")).lower()
        print(f"Target labels in file: {cfg.TARGET_POSITIVE_CODE}='{pos_lab}', {cfg.TARGET_NEGATIVE_CODE}='{neg_lab}'")
        if "pos" not in pos_lab or "neg" not in neg_lab:
            sys.exit(
                "ERROR: the labels for the target codes do not look like positive/negative.\n"
                f"  code {cfg.TARGET_POSITIVE_CODE} = '{pos_lab}', code {cfg.TARGET_NEGATIVE_CODE} = '{neg_lab}'\n"
                "Fix TARGET_POSITIVE_CODE / TARGET_NEGATIVE_CODE in config.py before continuing."
            )
        report.append(f"Target labels: positive='{pos_lab}', negative='{neg_lab}'")
    else:
        print("NOTE: no value labels available - could not double-check which code means 'positive'. Verify in the Recode Manual!")
        report.append("Target labels: NOT VERIFIED (no value labels found)")

    # ---- optional fever from the KR file
    kr_feats = [f for f in feats if f["source"] == "KR"]
    skipped = []
    if kr_feats:
        merged = False
        if kr_path is not None:
            kh = stata_header(kr_path)
            kr_missing = [v for v in cfg.KR_VARS.values() if v.lower() not in kh]
            if kr_missing:
                print(f"WARNING: KR variables not found {kr_missing}; skipping KR features. Check KR_VARS in config.py.")
                report.append(f"KR variables missing: {kr_missing}")
            else:
                kcols = list(cfg.KR_VARS.values())
                kraw, klabels = read_columns(kr_path, kcols, [cfg.KR_VARS["fever"]])
                kinv = {v.lower(): k for k, v in cfg.KR_VARS.items()}
                kraw = kraw.rename(columns=kinv)
                klabels = {kinv[v]: m for v, m in klabels.items() if v in kinv}
                kraw = kraw[kraw["line"].notna() & (kraw["line"] > 0)]
                keys = ["cluster", "household", "line"]
                kraw = kraw.drop_duplicates(keys)[keys + ["fever"]]
                for k in keys:
                    raw[k] = raw[k].astype("int64")
                    kraw[k] = kraw[k].astype("int64")
                before = len(raw)
                raw = raw.merge(kraw, on=keys, how="left")
                matched = raw["fever"].notna().mean()
                print(f"KR merge: fever found for {matched:.1%} of {before:,} children")
                report.append(f"KR merge: fever found for {matched:.1%} of children")
                if matched < 0.30:
                    print("WARNING: fewer than 30% matched - the merge keys are probably wrong. Dropping fever.")
                    raw = raw.drop(columns=["fever"])
                else:
                    labels["fever"] = klabels.get("fever", {})
                    merged = True
        if not merged:
            skipped = [f["name"] for f in kr_feats]
            feats = [f for f in feats if f["name"] not in skipped]
    # PR features that were not present
    for f in list(feats):
        if f["source"] == "PR" and f["name"] not in raw.columns:
            print(f"WARNING: feature '{f['name']}' skipped (variable missing).")
            skipped.append(f["name"])
            feats.remove(f)

    # ---- build clean columns
    out = pd.DataFrame(index=raw.index)
    manifest_features = []
    for f in feats:
        name, col = f["name"], raw[f["name"]]
        spec = {k: f[k] for k in ("name", "type", "label", "help")}
        if f["type"] == "numeric":
            x = pd.to_numeric(col, errors="coerce")
            if name == "hemoglobin":                      # DHS stores g/dl x 10; 99x = missing
                x = x.where(x < 990)
                if x.median() > 30:
                    x = x / 10.0
            out[name] = x
            lo, hi = (cfg.AGE_RANGE if name == "age_months" else (float(x.min()), float(x.max())))
            spec.update(min=float(lo), max=float(hi), step=f.get("step", 1))
        else:
            lab = labels.get(name, {})
            codes = col.map(_clean_code)
            text = codes.map(lambda c: lab.get(c, str(c)) if pd.notna(c) else np.nan)
            out[name] = text
            order = sorted({c for c in codes.dropna().unique()}, key=lambda c: (isinstance(c, str), c))
            options = []
            for c in order:
                t = lab.get(c, str(c))
                if t not in options:
                    options.append(t)
            spec.update(options=options)
        manifest_features.append(spec)

    out[cfg.TARGET_NAME] = raw[cfg.TARGET_NAME].values
    out["cluster"] = raw["cluster"].astype("int64").values
    out["weight"] = (raw["weight"] / 1_000_000).values if "weight" in raw else 1.0
    out = out.reset_index(drop=True)
    out.to_csv(cfg.PROCESSED_CSV, index=False, encoding="utf-8")

    manifest = {
        "features": manifest_features,
        "target": cfg.TARGET_NAME,
        "target_source": cfg.TARGET_SOURCE,
        "skipped_features": skipped,
        "country": cfg.COUNTRY,
        "survey_name": cfg.SURVEY_NAME,
    }
    cfg.FEATURE_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_summary(out, manifest, pr_path, kr_path)
    cfg.VARIABLE_CHECK.write_text("\n".join(report), encoding="utf-8")

    print(f"\nSaved {len(out):,} rows -> {cfg.PROCESSED_CSV}")
    print(f"Features used: {[f['name'] for f in manifest_features]}")
    if skipped:
        print(f"Features skipped: {skipped}")
    print(f"Positive rate: {out[cfg.TARGET_NAME].mean():.1%}")
    print("Next step:  python train_model.py")


def write_summary(df, manifest, pr_path, kr_path):
    """Real dataset statistics shown on the dashboard."""
    t = cfg.TARGET_NAME
    summary = {
        "country": cfg.COUNTRY,
        "survey_name": cfg.SURVEY_NAME,
        "files": [pr_path.name] + ([kr_path.name] if kr_path else []),
        "target": manifest["target_source"],
        "rows": int(len(df)),
        "clusters": int(df["cluster"].nunique()),
        "positive": int(df[t].sum()),
        "negative": int((1 - df[t]).sum()),
        "positive_rate": float(df[t].mean()),
        "missing_percent": {f["name"]: round(float(df[f["name"]].isna().mean() * 100), 2) for f in manifest["features"]},
        "numeric": {},
        "rate_by_group": {},
    }
    for f in manifest["features"]:
        s = df[f["name"]]
        if f["type"] == "numeric":
            summary["numeric"][f["name"]] = {k: round(float(v), 2) for k, v in
                                             s.describe()[["mean", "std", "min", "50%", "max"]].items()}
        else:
            g = df.groupby(f["name"])[t].agg(["mean", "count"])
            g = g[g["count"] >= 30]
            summary["rate_by_group"][f["name"]] = {
                "label": f["label"],
                "groups": [{"name": str(i), "rate": float(r["mean"]), "n": int(r["count"])} for i, r in g.iterrows()],
            }
    cfg.DATASET_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the processed malaria dataset from raw DHS files.")
    ap.add_argument("--list-columns", nargs="?", const="", metavar="TEXT",
                    help="list variable names/labels in your raw files (optionally filtered by TEXT)")
    args = ap.parse_args()
    if args.list_columns is not None:
        list_columns(args.list_columns)
    else:
        build()
