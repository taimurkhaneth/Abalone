# Abalone Age Predictor – ANN + Flask

A Flask web application that predicts the **number of rings (and therefore the age)** of an
abalone from simple physical measurements using an **Artificial Neural Network** (PyTorch).
Age in years = rings + 1.5, so the slow microscope ring-counting step is avoided.

* **Dataset:** Abalone – UCI Machine Learning Repository
  (<https://archive.ics.uci.edu/dataset/1/abalone>), 4,177 records
* **Problem type:** Regression  **Target column:** `Rings`
* **Model:** 10 inputs → Dense 64 (ReLU) → Dense 32 (ReLU) → 1 output, MSE loss, Adam optimizer
* **Test results:** RMSE ≈ 2.14 rings, MAE ≈ 1.52 rings, R² ≈ 0.60

## Project structure
```
abalone_ann/
├── app.py                   # Flask application (NumPy forward pass of the trained ANN)
├── task4_q1_ann.py          # trains the ANN and saves model + scaler
├── export_weights.py        # exports the trained weights + scaler for the web app
├── task4_q2_experiments.py  # activation / loss / optimizer experiments
├── model/                   # abalone_ann.pt, abalone_ann_weights.npz, scaler.pkl, features.json
├── templates/               # index.html (form), result.html
├── static/style.css
├── data/                    # original UCI abalone.data + abalone.names
├── requirements.txt         # web app dependencies (Flask, NumPy)
├── requirements-train.txt   # training dependencies (PyTorch, scikit-learn, ...)
├── vercel.json              # Vercel deployment configuration
└── Dockerfile               # optional Docker deployment
```

## Installation
```bash
git clone https://github.com/taimurkhaneth/Abalone.git
cd Abalone
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Flask application
```bash
python app.py
```
Open <http://localhost:7860> in the browser.

To retrain the model: `pip install -r requirements-train.txt`, run `python task4_q1_ann.py`, then `python export_weights.py`.

## How to use
1. Select the sex (Male, Female or Infant).
2. Enter length, diameter and height in **mm** and the four weights in **grams**.
   (The app divides them by 200, exactly like the scaling used in the UCI file.)
3. Click **Predict** – the predicted rings and the estimated age in years are shown.
Empty, out-of-range or non-numeric inputs are rejected with a clear error message.

## Deployment (Vercel)
PyTorch is too large for Vercel's 250 MB function limit, so the trained weights are exported with
`export_weights.py` to `model/abalone_ann_weights.npz` and the app runs the same network
(10 → 64 ReLU → 32 ReLU → 1) with NumPy. The predictions match the PyTorch model exactly.

Import this repository at vercel.com → **Add New → Project**; `vercel.json` tells Vercel to run
`app.py` with the Python runtime.

Dataset citation: W. Nash, T. Sellers, S. Talbot, A. Cawthorn and W. Ford, *Abalone*, UCI Machine
Learning Repository, 1994 (CC BY 4.0).
