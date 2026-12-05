"""
Automated end-to-end test.   Run from the project folder:   python -m pytest tests -q

It builds a SMALL FAKE DHS-shaped dataset in a temporary folder (see make_test_fixture.py),
then runs prepare_data -> train_model -> predict -> Flask app against it.
It checks that the code works. The fake data says nothing about malaria.
The real dataset/, models/ and reports/ folders are never touched.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from make_test_fixture import make  # noqa: E402


def run(script, tmp, *args):
    env = dict(os.environ, MALARIA_BASE_DIR=str(tmp))
    r = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"{script} failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("malaria")
    make(tmp / "dataset" / "raw")
    return tmp


def test_01_prepare(sandbox):
    out = run("prepare_data.py", sandbox)
    assert "Saved" in out
    manifest = json.loads((sandbox / "dataset/processed/feature_manifest.json").read_text())
    names = [f["name"] for f in manifest["features"]]
    assert names[0] == "age_months" and "fever" in names and "hemoglobin" not in names
    assert (sandbox / "dataset/processed/malaria_children.csv").exists()


def test_02_train(sandbox):
    out = run("train_model.py", sandbox)
    assert "TEST SET RESULTS" in out
    for f in ("models/malaria_model.joblib", "models/model_config.json", "reports/metrics.json",
              "reports/model_evaluation.txt", "reports/visualizations/roc_curve.png"):
        assert (sandbox / f).exists(), f
    m = json.loads((sandbox / "reports/metrics.json").read_text())
    assert m["split"]["train"] + m["split"]["validation"] + m["split"]["test"] == m["class_counts"]["negative"] + m["class_counts"]["positive"]


def test_03_predict_cli(sandbox):
    assert "\"ok\": true" in run("predict.py", sandbox, "--example")


def test_04_app(sandbox):
    code = f"""
import os, json
os.environ['MALARIA_BASE_DIR'] = r'{sandbox}'
from app import app
c = app.test_client()
for p in ['/', '/predict', '/dashboard', '/about', '/health']:
    assert c.get(p).status_code == 200, p
assert c.get('/nope').status_code == 404
cfg = json.load(open(r'{sandbox}/models/model_config.json'))
ok = {{f['name']: (30 if f['type']=='numeric' else f['options'][0]) for f in cfg['features']}}
r = c.post('/api/predict', json=ok); assert r.status_code == 200 and 0 <= r.json['score'] <= 1
bad = dict(ok, age_months=500); r = c.post('/api/predict', json=bad); assert r.status_code == 400 and 'age_months' in r.json['errors']
r = c.post('/api/predict', json={{}}); assert r.status_code == 400
r = c.post('/api/predict', data='nope', content_type='text/plain'); assert r.status_code == 400
print('APP OK')
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "APP OK" in r.stdout, r.stdout + r.stderr


def test_05_model_missing_is_handled(tmp_path):
    code = f"""
import os
os.environ['MALARIA_BASE_DIR'] = r'{tmp_path}'
from app import app
c = app.test_client()
assert c.get('/predict').status_code == 200
assert c.get('/dashboard').status_code == 200
assert c.post('/api/predict', json={{'a': 1}}).status_code == 503
print('NOMODEL OK')
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "NOMODEL OK" in r.stdout, r.stdout + r.stderr
