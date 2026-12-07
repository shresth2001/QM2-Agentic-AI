# E-Commerce Profitability & Management Decision-Support App

An interactive Streamlit decision-support application for diagnosing e-commerce profitability drivers, reconciling revenue and cost bridges, running what-if sensitivity scenarios, and performing goal-seeking analysis.

## Features
- **In-Memory CSV Upload & Validation**: Accepts any compatible e-commerce orders CSV regardless of filename. Data is processed strictly in server memory per session and cleared when removed or replaced.
- **Financial Reconciliation**: Reconciles Gross Sales, Discounts, Ordered Net Sales, Returned Order Sales, Realized Net Sales, Product Cost (COGS), Delivery Cost, Return Handling Cost, and Contribution Profit.
- **Descriptive & Diagnostic Analytics**: Interactive filters by date, city, category, campaign, sales channel, return status, and delivery timeliness, plus dynamically generated **Management Insights**.
- **What-If & Sensitivity Simulator**: Jointly models discount, return rate, list price, unit cost, delivery cost, and return-handling interventions without double-counting.
- **Goal-Seeking & Decision Support**: Searches for feasible minimum-effort lever combinations within user-defined bounds and distinguishes attainable targets from proven unattainable ones.

## Python Version
- **Local development**: Tested with Python `3.15` (`.venv`).
- **Cloud deployment (Streamlit Community Cloud)**: Recommended runtime Python `3.12` (compatible with Python `3.11`, `3.12`, or `3.13`).

## Local Setup & Run

```powershell
# 1. Create virtual environment (if not already created)
python -m venv .venv

# 2. Install dependencies into .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run the Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

## Cloud Deployment (Streamlit Community Cloud)
1. Push `app.py`, `analytics.py`, `requirements.txt`, `README.md`, and `.gitignore` to GitHub (do **not** commit `orders.csv` or `.venv/`).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to your repository, branch `main`, and main file `app.py`.
3. Select Python `3.12` in Advanced Settings if prompted, and deploy.
4. Upload your CSV dataset through the app's sidebar uploader at runtime.
