# 🛡️ Live Dynamic Insurance Premium Risk Profiler

> **Enterprise InsurTech AI Application** — Real-time parametric risk modeling and dynamic premium underwriting powered by **RandomForest Machine Learning** and **OpenWeatherMap Live REST Ingestion**.

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67+-FF4B4B.svg)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E.svg)](https://scikit-learn.org)
[![Privacy](https://img.shields.io/badge/Privacy-GDPR%20%2F%20CCPA%20Compliant-success.svg)](#privacy--compliance)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 📌 Executive Summary

Traditional auto insurance pricing relies on static actuarial tables, historical records, and generalized demographic brackets. The **Dynamic Insurance Risk Profiler** transforms this paradigm into **real-time parametric underwriting**:

1. Ingests live atmospheric conditions (visibility, wind velocity, precipitation, temperature) for any global city via **OpenWeatherMap API**.
2. Combines environmental hazards with driver behavioral telematics (driver age, past accident history).
3. Evaluates composite risk through an in-memory **RandomForestRegressor** ($R^2 = 0.91$, $\text{MAE} = 3.96$).
4. Computes actuarial risk-adjusted dynamic premiums with explainable multi-factor attribution.
5. Issues automated underwriting decisions (`Auto-Bind`, `Conditional Approval`, `Underwriting Review`, `Restricted Coverage`).
6. Provides an **offline scenario simulator** for testing extreme climate hazards (blizzards, hurricanes, heatwaves, zero-visibility fog).

---

## 🏗️ Architectural Overview

```
                                 ┌──────────────────────────────────┐
                                 │     OpenWeatherMap REST API      │
                                 │  (Live Atmospheric Conditions)   │
                                 └─────────────────┬────────────────┘
                                                   │
                                                   ▼
┌─────────────────────────┐              ┌──────────────────┐
│   Driver Demographics   │              │ Weather Client & │
│  & Accident Telematics  │              │ Scenario Presets │
└───────────┬─────────────┘              └─────────┬────────┘
            │                                      │
            └──────────────────┬───────────────────┘
                               │
                               ▼
        ┌──────────────────────────────────────────────┐
        │        Synthetic Data Engine (2,500 rows)     │
        │   - Zero PII · Privacy-Compliant Modeling    │
        └──────────────────────┬───────────────────────┘
                               │
                               ▼
        ┌──────────────────────────────────────────────┐
        │          RandomForestRegressor (200 trees)   │
        │      Trained on Physics-Grounded Hazard      │
        └──────────────────────┬───────────────────────┘
                               │
                               ▼
        ┌──────────────────────────────────────────────┐
        │            Actuarial Pricing Engine          │
        │  Risk Bands · Multipliers · Factor Breakdown │
        │  Underwriting Policy Binding Decision Engine │
        └──────────────────────┬───────────────────────┘
                               │
                               ▼
        ┌──────────────────────────────────────────────┐
        │        Streamlit Executive Dashboard         │
        │  - Dynamic Quoter & Scenario Comparator      │
        │  - Environmental Sensitivity Stress-Tester   │
        │  - Portfolio Underwriter & Batch CSV Upload  │
        │  - ML Governance & Feature Importance        │
        │  - Actuarial Methodology & JSON Quote Export │
        └──────────────────────────────────────────────┘
```

---

## 🚀 Key Features

### 1. 🛡️ Dynamic Underwriting Quoter
- **Real-Time API Ingestion**: Live weather lookup for international cities (e.g. London, Tokyo, New York, Mumbai).
- **Hazard Scoring (0–100)**: Calibrated composite index displayed on a reactive visual gauge.
- **Explainable Factor Attribution**: Itemized breakdown showing exact risk points contributed by Driver Age, Claims History, Visibility, Wind, Temperature, and Precipitation.
- **Underwriting Decision & Binding Engine**: Automated policy binding recommendations (`✅ AUTO-BIND ELIGIBLE`, `🟡 CONDITIONAL APPROVAL`, `🟠 UNDERWRITING REVIEW REQUIRED`, `🔴 RESTRICTED COVERAGE`) paired with actionable risk mitigation directives.
- **Interactive Atmospheric Stress-Tester**: Real-time sliders allowing underwriters to test how shifting wind speed, fog, or temperature affects policyholder pricing dynamically.
- **Interactive What-If Modeling**: Instantaneous simulation of "Clear Weather Discounts" and "Clean Driving / Defensive Training Offsets".
- **Downloadable Quotes**: One-click export of formal underwriting slips (`.json` and formatted `.txt`).

### 2. 🧪 Simulation & Offline Fallback Mode
- Ready for offline demos or rate-limited environments.
- 7 built-in extreme weather presets:
  - ☀️ *Clear & Sunny*
  - 🌧️ *Heavy Rainstorm & Slick Road*
  - 🌫️ *Dense Fog & Critical Low Visibility*
  - ❄️ *Sub-Zero Blizzard & Snow Drift*
  - 🌪️ *Severe Gale & Extreme Crosswinds*
  - 🔥 *Extreme Heatwave & Tire Blowout Hazard*
  - 🌀 *Tropical Cyclone & Catastrophic Gale*

### 3. 📊 Portfolio Underwriting & Batch Assessment
- Portfolio KPI summary: Total Active Book, Average Hazard Score, Monthly Gross Written Premium (GWP), High & Critical Risk Exposure %.
- Risk distribution histogram across 2,500 synthetic policyholders.
- Portfolio risk band breakdown (Low, Moderate, High, Critical).
- **Custom CSV Portfolio Uploader**: Upload your own customer/fleet dataset, automatically score applicants using batch ML inference, and export the enriched dataset as CSV.
- Standard 10-applicant benchmark fleet scoring suite.

### 4. 🤖 ML Governance & Explainability
- Evaluated with $R^2$, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).
- Global feature importance (Mean Decrease in Impurity).
- Full synthetic training dataset inspector with 1-click CSV download.

---

## 🧮 Actuarial Risk Formulation

The dynamic hazard index $H \in [0, 100]$ is computed using domain-grounded non-linear risk attribution:

$$H = \text{clamp}\left(R_{\text{age}} + R_{\text{accidents}} + R_{\text{visibility}} + R_{\text{wind}} + R_{\text{temp}} + R_{\text{rain}} + \epsilon, \, 0, \, 100\right)$$

Where:
- **$R_{\text{age}}$**: $+25$ points for $<25$ yrs, $+15$ points for $>65$ yrs, $0$ otherwise.
- **$R_{\text{accidents}}$**: $+8 \times N_{\text{accidents}}$ (prior loss history loading).
- **$R_{\text{visibility}}$**: $\text{clamp}\left(100 - \frac{V_{\text{meters}}}{100}, \, 0, \, 40\right)$.
- **$R_{\text{wind}}$**: $\text{clamp}\left(\frac{W_{\text{km/h}}}{3}, \, 0, \, 20\right)$.
- **$R_{\text{temp}}$**: $+10$ points if $T < 0^\circ\text{C}$ or $T > 40^\circ\text{C}$.
- **$R_{\text{rain}}$**: $+12$ points for active precipitation (friction loss).
- **$\epsilon \sim \mathcal{N}(0, 3^2)$**: Stochastic variance (mean $0$, standard deviation $\sigma = 3$).

### Risk Tier & Multiplier Schedule

| Risk Tier | Hazard Range | Multiplier | Actuarial Risk Loading | Description |
|:---|:---:|:---:|:---:|:---|
| 🟢 **Low Risk** | 0 – 24.9 | **x1.00** | +0% (Baseline) | Standard baseline risk. Clear weather & clean profile. |
| 🟡 **Moderate Risk** | 25 – 49.9 | **x1.35** | +35% Loading | Mild elevation due to minor rain, wind, or age group. |
| 🟠 **High Risk** | 50 – 74.9 | **x1.75** | +75% Loading | Significant risk factors: adverse weather or prior claims. |
| 🔴 **Critical Risk** | 75 – 100 | **x2.40** | +140% Loading | Compounding hazard: extreme weather & high-risk record. |

---

## 📂 Project Directory Structure

```
insurance-risk-profiler/
├── app.py                      # Main Streamlit Dashboard Application
├── requirements.txt            # Python package requirements
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules (venv, caches, env)
├── LICENSE                     # MIT Open Source License
├── run.bat                     # Windows 1-click batch launcher
├── run.ps1                     # PowerShell launcher script
├── README.md                   # Complete architectural documentation
├── core/                       # Modular business logic & ML core
│   ├── __init__.py             # Package exports
│   ├── config.py               # Constants, risk bands & weather presets
│   ├── synthetic_data.py       # Physics-grounded data generator
│   ├── model.py                # RandomForestRegressor wrapper & metrics
│   ├── weather.py              # OpenWeatherMap client & simulation engine
│   └── pricing.py              # Actuarial pricing, decisions & quotes
└── tests/                      # Automated unit test suite
    └── test_risk_engine.py     # 16 comprehensive unit tests
```

---

## ⚡ Quickstart Guide

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.11, 3.12, 3.14)
- Internet connection (for live weather) or use the built-in offline simulator.

### 2. Installation & Configuration
```bash
# 1. Clone the repository
git clone https://github.com/dharun-y/Insurance-risk-profiler.git
cd Insurance-risk-profiler

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate        # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure your OpenWeatherMap API key for live weather
copy .env.example .env         # Windows (or cp .env.example .env on macOS/Linux)
# Edit .env and replace the placeholder with your key from https://home.openweathermap.org/api_keys
```

### 3. Launching the Application

#### Option A: 1-Click Launch (Windows)
Double-click `run.bat` or execute in PowerShell:
```powershell
.\run.ps1
```

#### Option B: Manual Execution
```bash
.\venv\Scripts\activate
streamlit run app.py
```
The application will launch in your browser at `http://localhost:8501`.

### 4. Cloud Deployment (Streamlit Community Cloud)
1. Push this repository to GitHub (`.env`, `.streamlit/secrets.toml`, and `venv/` are excluded via `.gitignore`).
2. Deploy `app.py` on [share.streamlit.io](https://share.streamlit.io) with Python 3.11 or 3.12.
3. Under **App Settings → Secrets**, add:
   ```toml
   OWM_API_KEY = "your_openweathermap_api_key"
   ```

---

## 🧪 Running Automated Tests

Run the test suite from the project directory:

```bash
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Output:
```
................
----------------------------------------------------------------------
Ran 16 tests in 0.774s

OK
```

All 16 unit tests validate:
- Synthetic dataset generation & column schema
- Theoretical risk calculation bounds & domain logic
- RandomForest training, $R^2 > 0.85$, and MAE thresholds
- Single-sample inference clamping within $[0, 100]$
- Batch inference across multi-profile DataFrames
- Feature importance normalization ($\sum = 1.0$)
- Actuarial risk tier classification and boundary clamping
- Premium pricing calculations and multiplier application
- Underwriting decision engine across all 4 risk tiers
- Multi-factor risk decomposition attribution
- Formal policy quote generation and slip formatting
- Live weather client & simulation preset integrity (including Blizzard, Heatwave, Cyclone)

---

## 🔒 Privacy & Compliance

- **Zero PII**: No names, social security numbers, vehicle identification numbers (VIN), or residential addresses are collected.
- **GDPR & CCPA Compliant**: Relies strictly on anonymous synthetic statistical distributions and aggregate atmospheric data.
- **Volatile Execution**: All inferences and quote calculations occur transiently in memory.

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
