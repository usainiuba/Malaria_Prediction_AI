"""
make_test_fixture.py - builds a SMALL, FAKE, DHS-shaped dataset used ONLY by the automated tests.

!! This data is random. It exists purely to prove that prepare_data.py -> train_model.py ->
!! predict.py -> app.py work together on files shaped like DHS recodes. Never train your real
!! model on it and never quote any number produced from it.

Usage:  python tests/make_test_fixture.py <output_raw_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make(out_dir, n_clusters=120, seed=0):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in range(1, n_clusters + 1):
        risk = rng.normal(0, 0.8)
        for h in range(1, int(rng.integers(8, 14)) + 1):
            for line in range(1, int(rng.integers(2, 6)) + 1):
                rows.append((c, h, line, risk))
    d = pd.DataFrame(rows, columns=["hv001", "hv002", "hvidx", "risk"])
    n = len(d)
    d["hv005"] = rng.integers(400_000, 2_500_000, n)
    child = rng.random(n) < 0.6
    d["hc1"] = np.where(child, rng.integers(0, 70, n), np.nan)
    d["hv104"] = pd.Categorical.from_codes(rng.integers(0, 2, n), ["male", "female"])
    d["hv025"] = pd.Categorical.from_codes(rng.integers(0, 2, n), ["urban", "rural"])
    d["hv024"] = pd.Categorical.from_codes(rng.integers(0, 6, n), [f"state {i}" for i in range(6)])
    d["hv270"] = pd.Categorical.from_codes(rng.integers(0, 5, n), ["poorest", "poorer", "middle", "richer", "richest"])
    d["hml12"] = pd.Categorical.from_codes(rng.integers(0, 3, n), ["no net", "only treated nets", "only untreated nets"])
    logit = -1.2 + d["risk"] + 0.5 * (d["hv025"].cat.codes == 1) - 0.2 * d["hv270"].cat.codes
    pos = rng.random(n) < 1 / (1 + np.exp(-logit))
    res = np.where(pos, 1, 0)
    res = np.where(rng.random(n) < 0.03, 2, res)                         # a few "indeterminate"
    d["hml32"] = pd.Categorical.from_codes(res, ["negative", "positive", "indeterminate"])
    d["hml35"] = pd.Categorical.from_codes(np.where(pos, 1, 0), ["negative", "positive"])
    d["hc53"] = rng.integers(60, 140, n)
    pr = d.drop(columns="risk")
    # blank out results for non-children
    pr.loc[~child, ["hml32", "hml35"]] = np.nan
    pr.to_stata(out_dir / "NGPR99FL.DTA", write_index=False, version=118, variable_labels={
        "hv001": "Cluster number", "hv005": "Sample weight", "hc1": "Child's age in months",
        "hv104": "Sex of household member", "hv025": "Type of place of residence",
        "hv024": "State", "hv270": "Wealth index combined", "hml12": "Type of mosquito net slept under last night",
        "hml32": "Final result of malaria from blood smear test", "hml35": "Result of malaria rapid test",
        "hc53": "Hemoglobin level (g/dl - 1 decimal)"})

    k = d[child].copy()
    kr = pd.DataFrame({"v001": k["hv001"].values, "v002": k["hv002"].values, "b16": k["hvidx"].values})
    f = (rng.random(len(kr)) < (0.25 + 0.4 * pos[child]))
    kr["h22"] = pd.Categorical.from_codes(f.astype(int), ["no", "yes"])
    kr.to_stata(out_dir / "NGKR99FL.DTA", write_index=False, version=118,
                variable_labels={"h22": "Had fever in last two weeks"})
    return out_dir


if __name__ == "__main__":
    make(sys.argv[1])
    print("fixture written to", sys.argv[1])
