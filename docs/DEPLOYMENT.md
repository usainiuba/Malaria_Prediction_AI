# Deployment guide (free options)

Free tiers change often. The limits below were read from the providers' documentation while this project was built; **re-check them before you rely on any of them**, and never assume free hosting is permanent or unlimited.

## What gets deployed

The code, templates, `static/`, and the **trained model** in `models/` (+ `reports/` for the dashboard). **Do not** deploy `dataset/raw` or `dataset/processed` (DHS licence). `.gitignore` and `.dockerignore` already exclude them.

Train locally first (`prepare_data.py`, `train_model.py`), confirm the app works, then commit `models/` and `reports/`. Deploy with the same scikit-learn version you trained with (the model file is version-sensitive): pin it, e.g. run `pip freeze | findstr scikit` (Windows) or `pip freeze | grep scikit` and set that exact version in `requirements.txt`.

## 1. Put the project on GitHub

```bash
cd malaria_prediction_ai
git init
git add .
git status                     # confirm no dataset files are listed!
git commit -m "MalariaScan AI"
```
Create an empty repository on github.com (no README), then:
```bash
git remote add origin https://github.com/<you>/<repo>.git
git branch -M main
git push -u origin main
```
Check on github.com that `dataset/raw` contains only `.gitkeep`. If the repo is public, remember your trained model and charts become public too.

## 2. Render (best fit for this Flask app)

Current free web service limits (Render docs): 750 instance hours per workspace per month; the service **spins down after 15 minutes without traffic** and takes about a minute to wake; no persistent disk; one instance; Render may restart it at any time; bandwidth and build minutes are capped (overage is billed if you add a card, otherwise services are suspended for the month).

Steps:
1. Sign up at render.com and connect your GitHub account.
2. **New > Web Service**, pick the repository.
3. Runtime: Python. Build command: `pip install -r requirements.txt`. Start command: `gunicorn app:app --workers 1 --timeout 60`. Instance type: Free. (Or use the included `render.yaml` as a Blueprint.)
4. Environment variables: none are required. Optionally set `PYTHON_VERSION` to the version you trained with.
5. Click **Create Web Service**. When the build finishes, your public URL is shown at the top of the service page (`https://<name>.onrender.com`).
6. **Update:** `git push` to `main`; Render redeploys automatically (auto-deploy is on by default).

## 3. Hugging Face Spaces

As of the Hub documentation read for this guide, Static Spaces are free, but **Docker and Gradio Spaces were listed as requiring a paid plan** (PRO/Team/Enterprise), with free CPU Basic (2 vCPU, 16 GB) mentioned for hardware. This looks like a recent policy change and community threads discuss it, so verify on huggingface.co/pricing and the Spaces docs before planning around it. This Flask app needs a Docker Space (the `Dockerfile` is included and listens on port 7860). If Docker Spaces are available to your account:

1. Create a Space at huggingface.co/new-space, SDK **Docker**.
2. Clone it, copy the project files in, and add this header at the very top of the Space's `README.md`:
   ```
   ---
   title: MalariaScan AI
   emoji: 🩺
   sdk: docker
   app_port: 7860
   ---
   ```
3. `git add . && git commit -m "deploy" && git push`. The Space builds and gives you `https://huggingface.co/spaces/<user>/<name>`.
4. Free Spaces sleep when idle. Update by pushing again.

## 4. Streamlit Community Cloud

**Not suitable as is.** It runs Streamlit apps only; a Flask app cannot be hosted there. Using it would mean rewriting the interface as a Streamlit script that imports `predict.Predictor`. That is a reasonable future step (the prediction code is already separate) but it is not included.

## Comparison

| | Render free | Hugging Face Space | Streamlit Cloud |
|---|---|---|---|
| Runs this Flask app | Yes | Yes, via Docker (check plan) | No (needs rewrite) |
| Idle behaviour | Sleeps after 15 min, ~1 min cold start | Sleeps when idle | Sleeps when idle |
| Persistent storage | None | None (50 GB non-persistent disk) | None |
| Cost certainty | Free tier, limits can change | Docker may need paid plan | Free |

## Troubleshooting

- **Model fails to load on the server:** scikit-learn version differs from training. Pin it and retrain, or deploy the same version.
- **Dashboard empty:** `reports/` was not committed.
- **First request is slow on Render:** it was asleep; wait a minute.
- **Application error on start:** check the logs for a missing file in `models/`.
