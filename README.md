# NOAA Storm Events — EDA and two-part model prototype

A reproducible student project based on NOAA Storm Events **details** data for the 50 US states, 2021–2025. It follows the Part I research question: can property damage of a newly reported event be predicted from state, event type and season/month?

## Open in VS Code

1. Download and unzip this repository, then open the folder in **VS Code** (`File > Open Folder`).
2. In the integrated terminal:

   ```bash
   # Python 3.11 (see .python-version)
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements-lock.txt   # exact, pinned versions
   python -m pip install -e . --no-deps             # the noaa_storm package itself
   ```

   `pyproject.toml` lists the direct dependencies with minimum versions; `requirements-lock.txt` pins every package (including transitive ones) so results can be reproduced exactly. After changing dependencies, regenerate the lock file with the command at the top of it.
3. Get the pinned NOAA files for 2021–2026 with `python fetch_data.py` (see `data/README.md`).
4. Run:

   ```bash
   python problem_definition.py                                 # numbers, figures and tables for the Problem Definition report
   python eda.py --data data --out outputs
   python develop_candidates.py                                 # Model Development I: checks + defaults table
   python develop_training.py                                   # Model Development II: tuning and fits (add --q3 once data/tornado_leadtime.csv exists)
   python tornado_leadtime.py                                   # Q3 data: IEM warning lead times joined to NOAA tornadoes (needs internet once)
   python train.py --data data
   python assure_q1.py                                          # Model Assurance I: backtest of the Q1 candidates
   python assure_extra.py                                       # Model Assurance I: winner's curse, Diebold-Mariano, USD errors, Q3 checks
   python assure_backtest.py --data data --out outputs/assure   # earlier event-level backtest
   streamlit run app.py                                         # the app: Q1 forecast, Q2 states, Q3 warnings, assumptions (old app: app_old.py)
   pytest -q
   ```

The four EDA charts and six CSV summaries appear in `outputs/`. The Streamlit app visualizes those charts. The `train.py` model is **exploratory**, not validated for deployment.

## Where the models are

All candidate models (baseline, champion, challenger) for the three research
questions are defined in `models.py`. `assure_backtest.py` imports them from there.

If you get `No module named 'noaa_storm'`, run `python -m pip install -e . --no-deps` once inside the venv.

## Two-part model

1. Logistic regression estimates the probability that **observed** property damage is positive.
2. Ridge on `log1p(positive damage)` estimates a typical positive amount.

The product of probability and back-transformed log prediction is an **illustrative score**, **not a calibrated expected dollar loss**. An actuarial expected loss would require a conditional mean model or a justified retransformation correction and validation. Missing damage is excluded from fitting, never converted to zero. Missingness may be non-random.

## Modelling and leakage cautions

- The example holdout splits by `(YEAR, EPISODE_ID)` to avoid splitting the same episode between train and test; a **temporal holdout** is still needed for future deployment claims.
- Hyperparameters are not tuned on the holdout. For model selection, introduce grouped cross-validation inside training and preserve an untouched final test.
- Only `STATE`, `EVENT_TYPE`, `MONTH` are used; fatalities, realized damage, narratives and other post-event information are excluded.
- The application intentionally does **not** show unvalidated damage predictions.
- `EPISODE_ID` is used for splitting, not as a predictor.
- The project does not redistribute NOAA CSVs; source: https://www.ncei.noaa.gov/access/storm-events-database

## GitHub

Create an empty repository on GitHub and run in the VS Code terminal:

```bash
git init
git add .
git commit -m "Initial NOAA EDA and two-part model prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

GitHub Actions runs tests on pushes. Never commit raw data, passwords or API keys. Verify `git status` before pushing.
