# AI Code Reviewer

A local Python code quality dashboard. It combines explainable AST rules with a logistic regression model trained on synthetic examples. The app gives optimization suggestions and never executes pasted code.

## Run on Windows

Install Python 3.12, open PowerShell in this folder, and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The browser opens the local app. No Gemini account or API key is needed.

## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Project structure

- `app.py` contains the Streamlit interface.
- `review_engine.py` extracts AST features, runs rules, and trains logistic regression.
- `training_data.py` defines synthetic examples and a family-based train/test split.
- `tests/` checks the engine and the interface.

## Demo in an interview

1. Select **Nested lookup** and click **Review code**.
2. Show the line number and explain why nested loops may become expensive.
3. Select **Single pass**, run the review, and compare the signals.
4. Open **Model & data** to explain the training examples and held-out split.

## Scope and limitations

The model is trained on a small synthetic dataset and the signal is not a bug probability. The rules cover nested loops and repeated `sorted`, `sum`, `min`, or `max` calls. A limited refactor preview can move a calculation outside a loop. It assumes the input stays unchanged and the calculation is safe before the loop. Preview formatting and comments can change. Review changes manually and test their behavior.

## Deploy to Streamlit Community Cloud

Create a GitHub repository and upload the **contents of this folder** to its root. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point. No API credentials are needed.
