# HealthTrack AI

AI-powered symptom checker built with Flask and scikit-learn. Enter your symptoms and get the top likely conditions with confidence scores from a Naive Bayes model trained on a mock dataset. An educational demo, not medical advice.

## Features
- Symptom input form with validation ("Please enter at least one symptom")
- ML model that returns the top 3 conditions with confidence scores
- Results page with confidence bars and a **Save results** option
- Saved results page (timestamps shown in IST)
- Graceful error handling ("Unable to predict conditions at this time")
- Automated tests (pytest)

## Setup and run (Windows PowerShell)
```
git clone https://github.com/Vautrey-Akshit-123/healthtrack-ai.git
cd healthtrack-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python model.py        # trains the model and prints cross-validation accuracy
python app.py          # then open http://127.0.0.1:5000
python -m pytest -v    # run the tests
```
On macOS/Linux, activate with `source .venv/bin/activate`.

## How to use
1. Open http://127.0.0.1:5000 and type symptoms separated by commas, e.g. `fever, body aches, chills`.
2. Click **Check conditions** to see the top 3 conditions with confidence scores.
3. Click **Save results** to store them; view them at `/saved`.

### Examples
| Input | Output |
|---|---|
| *(empty)* | Error: `Please enter at least one symptom` |
| `fever, body aches, chills` | Influenza 95.4%, COVID-19 3.9%, Strep Throat 0.4% |
| `fever, blorp` | Normal result for fever; `blorp` is listed as "not recognised (ignored)" |
| `blorp` | Error: `Unable to predict conditions at this time` |

## Model
- **Data:** `data/symptoms.csv` holds 60 synthetic mock rows (generated with AI assistance, as the brief asks for a mock dataset): 10 conditions x 6 examples each, 45 distinct symptoms. It is not clinical data.
- **Features:** each patient becomes a multi-hot vector over the symptom vocabulary (1 if the symptom is present, else 0).
- **Algorithm:** Bernoulli Naive Bayes (`alpha=0.5` smoothing). `predict_proba` gives a probability per condition, shown as a percentage. The top 3 are always returned.
- **Evaluation:** 4-fold cross-validation accuracy is about **95%** (`python model.py`). This number is high because the dataset is small, clean and synthetic, with consistent symptom patterns and no noise. It shows the pipeline works end to end, but says little about real-world accuracy. Real clinical data would be messier and would need proper validation and medical review.

## Project structure
```
app.py            Flask app: routes, validation, saving
model.py          Input normalization, model training, prediction, evaluation
data/symptoms.csv Mock training dataset
templates/        HTML pages (Jinja2)
tests/            pytest suite
```

## Key decisions
- **Naive Bayes:** works well on very small datasets, trains instantly, outputs probabilities, and is easy to explain.
- **Separation of concerns:** `model.py` has no Flask code; `app.py` does not know how the model works. Only `PredictionError` connects them.
- **Single validation function:** `predict_or_error()` is used by both `/predict` and `/save`.
- **Server-side re-prediction on save:** `/save` re-runs the model instead of trusting results posted from the browser, so saved data cannot be forged.
- **Security:** Jinja auto-escaping (tested against a `<script>` input), a 500-character input cap, and a file lock around saves.
- **Status codes:** 400 for bad input, 422 when the input is valid but no prediction is possible.
- **Time:** timestamps are stored with a timezone and displayed in IST.

## Limitations
- Mock data and a simple model; it cannot diagnose and must not be used for medical decisions.
- No authentication or CSRF protection (out of scope for this exercise).
- Results are saved in a local JSON file, which is not suitable for production or multiple processes.

## AI usage
- **Tool:** Claude (Anthropic), used as a coding guide throughout the project.
- **What it touched:** the project plan; the initial drafts of `model.py`, `app.py`, the HTML templates, the mock dataset, the test suite and this README.
- **What I verified and changed:** I ran every command myself and read through each file to understand it. I tested every case in the browser (empty input, valid symptoms, unrecognised symptoms, save, and the saved list) and ran the pytest suite (17 passed). I noticed that saved timestamps were showing in UTC instead of Indian time, and had the code changed to store and display IST. I fixed my own setup problems, such as files created in the wrong folder and a wrong `.gitignore`. I made commits in small steps using my own commit messages.