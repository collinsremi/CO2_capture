# MEA CO₂ Capture ML Project — Setup & Deployment Guide

## Files in this package
| File | Purpose |
|------|---------|
| `CO2_dataset.csv` | 300-point dummy dataset (replace with Aspen Plus data) |
| `generate_data.py` | Script that generated the dummy dataset |
| `train_models.py` | Trains ANN, RF, GB models + SHAP + GA optimisation |
| `app.py` | Streamlit web application |

---

## Step 1 — Install Python packages
Open your terminal/command prompt and run:
```
pip install numpy pandas scipy scikit-learn xgboost shap matplotlib seaborn streamlit joblib
```

---

## Step 2 — Train the models
```
python train_models.py
```
This creates a `models/` folder with saved models and a `plots/` folder with all figures.

---

## Step 3 — Run the web app locally
```
streamlit run app.py
```
Your browser will open automatically at http://localhost:8501

---

## Step 4 — Deploy FREE on Streamlit Cloud (anyone can access on phone/laptop)

1. Create a free account at https://share.streamlit.io
2. Upload your project to GitHub (free account at github.com)
3. On Streamlit Cloud, click "New app" → connect your GitHub repo → select app.py
4. Click Deploy — you get a public link like: https://yourname-co2-capture.streamlit.app

**No credit card. No payment. Completely free.**

---

## Step 5 — Swap in your Aspen Plus data
When your Aspen Plus simulation is ready:
1. Export your results as a CSV with these exact column names:
   - Flue_Gas_Flow_kmolhr
   - Inlet_CO2_mol%
   - Absorber_Temp_C
   - MEA_Concentration_wt%
   - LG_Ratio
   - CO2_Capture_Efficiency_%
   - Reboiler_Duty_MJ_kgCO2
2. Replace CO2_dataset.csv with your file
3. Rerun: python train_models.py
4. Rerun: streamlit run app.py
Everything else works automatically.

---

## Thesis methodology statement
> "A machine learning surrogate modelling framework was developed in Python 3.11 
> using three algorithms — Artificial Neural Networks (ANN), Random Forest (RF), 
> and Gradient Boosting (GB) — to predict CO₂ capture efficiency and specific 
> reboiler duty. Models were trained on a 300-point dataset generated from 
> process simulation, with an 80/20 train-test split. Feature importance was 
> assessed using SHAP values, and a Genetic Algorithm implemented in Python 
> was used to identify optimal operating conditions. The trained surrogate model 
> was deployed as an interactive web application using the Streamlit framework."
