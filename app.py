import json
import os

import numpy as np
from flask import Flask, render_template, request

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

meta = json.load(open(os.path.join(BASE, "model", "features.json")))
FEATURES = meta["features"]
SEX_CATEGORIES = meta["sex_categories"]
SCALER_MEAN = np.array(meta["scaler_mean"], dtype=np.float32)
SCALER_SCALE = np.array(meta["scaler_scale"], dtype=np.float32)

weights = np.load(os.path.join(BASE, "model", "abalone_ann_weights.npz"))
W1, b1 = weights["W1"], weights["b1"]
W2, b2 = weights["W2"], weights["b2"]
W3, b3 = weights["W3"], weights["b3"]


def relu(z):
    return np.maximum(z, 0.0)


def ann_forward(x):
    h1 = relu(x @ W1.T + b1)
    h2 = relu(h1 @ W2.T + b2)
    return h2 @ W3.T + b3


SCALE_FACTOR = 200.0

NUMERIC_FIELDS = [
    ("Length", "Length – longest shell measurement (mm)", 91, 10, 170),
    ("Diameter", "Diameter – perpendicular to length (mm)", 73, 10, 135),
    ("Height", "Height – with meat in shell (mm)", 19, 1, 230),
    ("Whole_weight", "Whole weight (g)", 102.8, 0.4, 570),
    ("Shucked_weight", "Shucked (meat) weight (g)", 44.9, 0.2, 300),
    ("Viscera_weight", "Viscera (gut) weight (g)", 20.2, 0.1, 155),
    ("Shell_weight", "Shell weight after drying (g)", 30.0, 0.3, 205),
]
SEX_LABELS = {"M": "Male", "F": "Female", "I": "Infant"}

def validate(form):
    values, errors = {}, []
    sex = form.get("sex", "").strip()
    if sex not in SEX_CATEGORIES:
        errors.append("Please choose the sex of the abalone (Male, Female or Infant).")
    else:
        for c in SEX_CATEGORIES:
            values["Sex_" + c] = 1.0 if c == sex else 0.0
    for name, label, _, lo, hi in NUMERIC_FIELDS:
        raw = form.get(name, "").strip()
        if raw == "":
            errors.append(f"'{label}' is required.")
            continue
        try:
            v = float(raw)
        except ValueError:
            errors.append(f"'{label}' must be a number (you entered '{raw}').")
            continue
        if not (lo <= v <= hi):
            errors.append(f"'{label}' should be between {lo} and {hi}.")
            continue
        values[name] = v / SCALE_FACTOR
    if not errors and values["Shucked_weight"] > values["Whole_weight"]:
        errors.append("Shucked weight cannot be greater than the whole weight.")
    return values, errors

def predict_rings(values):
    x = np.array([[values[f] for f in FEATURES]], dtype=np.float32)
    x = (x - SCALER_MEAN) / SCALER_SCALE
    rings = float(ann_forward(x)[0, 0])
    return max(rings, 1.0)


@app.route("/")
def home():
    return render_template("index.html", fields=NUMERIC_FIELDS, sexes=SEX_LABELS, form={}, errors=[])

@app.route("/predict", methods=["POST"])
def predict():
    values, errors = validate(request.form)
    if errors:
        return render_template("index.html", fields=NUMERIC_FIELDS, sexes=SEX_LABELS,
                               form=request.form, errors=errors), 400
    rings = predict_rings(values)
    return render_template("result.html", rings=round(rings, 2), age=round(rings + 1.5, 1),
                           inputs=request.form, fields=NUMERIC_FIELDS,
                           sex=SEX_LABELS[request.form["sex"]])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
