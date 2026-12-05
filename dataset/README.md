# Where to put your dataset

```
malaria_prediction_ai/
└── dataset/
    ├── raw/          <-- PUT THE DOWNLOADED DHS FILES HERE
    └── processed/    <-- created automatically (do not edit)
```

## What to put in `dataset/raw/`

From the DHS Program download page for **Nigeria MIS 2021** (and optionally NDHS 2018), download the **Stata (.DTA)** format of:

| File | DHS name pattern | Needed? | Provides |
|---|---|---|---|
| Household Member Recode | `NG__PR__FL.DTA` (the 3rd-4th letters are `PR`) | **Required** | malaria test result, child's age, sex, residence, state, wealth, net use |
| Children's Recode | `NG__KR__FL.DTA` (3rd-4th letters `KR`) | Optional | fever in the last 2 weeks |

You can drop the downloaded **`.zip` files directly** into `dataset/raw/` - `prepare_data.py` extracts them. Already-extracted `.DTA` files (even inside sub-folders) also work. Keep the original file names.

Also download the **Recode Manual (PDF)** from the same page and keep it for reference (do not need to put it here).

## Check what your files contain

```bash
python prepare_data.py --list-columns          # every variable + label
python prepare_data.py --list-columns hml      # only variables containing "hml"
```

Compare with `PR_VARS` / `KR_VARS` in `config.py`. If a name differs in your file, edit it there. Nothing else needs to change.

## Licence reminder

DHS data are free to registered users but **must not be redistributed**. `.gitignore` already excludes this folder's contents so they are not uploaded to GitHub. Do not put the data in a public repository, Docker image or deployed Space.
