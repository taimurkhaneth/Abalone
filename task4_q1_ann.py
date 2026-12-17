import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

pd.set_option("display.width", 105)
pd.set_option("display.max_columns", 20)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

COLS = ["Sex", "Length", "Diameter", "Height", "Whole_weight",
        "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings"]
df = pd.read_csv("data/abalone.data", header=None, names=COLS)

print("Shape of dataset :", df.shape)
print("\nColumns :", list(df.columns))
print("\nData types :\n", df.dtypes)
print("\nFirst 5 rows :\n", df.head())
print("\nStatistical summary :\n", df.describe().round(3))

print("\nMissing values per column :\n", df.isnull().sum())

num_cols = df.select_dtypes(include="number").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

print("Rows with Height = 0 :", (df["Height"] == 0).sum())
df = df[df["Height"] > 0].reset_index(drop=True)
print("Shape after cleaning :", df.shape)

df = pd.get_dummies(df, columns=["Sex"], dtype=float)

TARGET = "Rings"
FEATURES = [c for c in df.columns if c != TARGET]
X = df[FEATURES].values.astype(np.float32)
y = df[TARGET].values.astype(np.float32).reshape(-1, 1)
print("\nInput features (%d) :" % len(FEATURES), FEATURES)
print("Target variable    :", TARGET)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=SEED)

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_val = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)
print("\nTrain size: %d | Validation size: %d | Test size: %d" % (len(X_tr), len(X_val), len(X_test)))

to_t = lambda a: torch.tensor(a, dtype=torch.float32)
X_tr_t, X_val_t, X_test_t = to_t(X_tr), to_t(X_val), to_t(X_test_s)
y_tr_t, y_val_t = to_t(y_tr), to_t(y_val)

model = nn.Sequential(
    nn.Linear(len(FEATURES), 64), nn.ReLU(),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 1)
)

print("\n================ MODEL SUMMARY ================")
print(model)
print("\n%-22s %-12s %-10s" % ("Layer", "Neurons", "Params"))
print("%-22s %-12d %-10s" % ("Input layer", len(FEATURES), "-"))
names = ["Hidden layer 1 (ReLU)", "Hidden layer 2 (ReLU)", "Output layer (Linear)"]
for name, layer in zip(names, [m for m in model if isinstance(m, nn.Linear)]):
    p = sum(t.numel() for t in layer.parameters())
    print("%-22s %-12d %-10d" % (name, layer.out_features, p))
print("Total trainable parameters:", sum(p.numel() for p in model.parameters()))

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
EPOCHS, BATCH = 100, 32
history = {"train_loss": [], "val_loss": [], "train_mae": [], "val_mae": []}

print("\n================ TRAINING ================")
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(X_tr_t))
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        optimizer.zero_grad()
        loss = loss_fn(model(X_tr_t[idx]), y_tr_t[idx])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        p_tr, p_val = model(X_tr_t), model(X_val_t)
        history["train_loss"].append(loss_fn(p_tr, y_tr_t).item())
        history["val_loss"].append(loss_fn(p_val, y_val_t).item())
        history["train_mae"].append(torch.mean(torch.abs(p_tr - y_tr_t)).item())
        history["val_mae"].append(torch.mean(torch.abs(p_val - y_val_t)).item())
    if epoch == 1 or epoch % 10 == 0:
        print("Epoch %3d/%d - loss: %.4f - mae: %.4f - val_loss: %.4f - val_mae: %.4f" % (
            epoch, EPOCHS, history["train_loss"][-1], history["train_mae"][-1],
            history["val_loss"][-1], history["val_mae"][-1]))

model.eval()
with torch.no_grad():
    y_pred = model(X_test_t).numpy()
mse = mean_squared_error(y_test, y_pred)
print("\n================ TEST RESULTS ================")
print("Test MSE  : %.4f" % mse)
print("Test RMSE : %.4f" % np.sqrt(mse))
print("Test MAE  : %.4f" % mean_absolute_error(y_test, y_pred))
print("Test R2   : %.4f" % r2_score(y_test, y_pred))
print("\nSample predictions (actual vs predicted):")
for a, p in list(zip(y_test[:8, 0], y_pred[:8, 0])):
    print("  actual = %d rings   predicted = %.2f rings  (age ~ %.1f years)" % (a, p, p + 1.5))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(history["train_loss"], label="Training loss")
ax[0].plot(history["val_loss"], label="Validation loss")
ax[0].set_title("Training vs Validation Loss (MSE)"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("MSE"); ax[0].legend()
ax[1].plot(history["train_mae"], label="Training MAE")
ax[1].plot(history["val_mae"], label="Validation MAE")
ax[1].set_title("Training vs Validation MAE"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("MAE"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/q1_loss_curves.png", dpi=130)

plt.figure(figsize=(6, 5))
plt.scatter(y_test[:, 0], y_pred[:, 0], alpha=0.35, s=12)
plt.plot([1, 29], [1, 29], "r--", label="Perfect prediction")
plt.xlabel("Actual rings"); plt.ylabel("Predicted rings"); plt.title("Actual vs Predicted (Test set)")
plt.legend(); plt.tight_layout(); plt.savefig("outputs/q1_actual_vs_pred.png", dpi=130)

torch.save(model.state_dict(), "model/abalone_ann.pt")
joblib.dump(scaler, "model/scaler.pkl")
json.dump({"features": FEATURES, "sex_categories": ["F", "I", "M"]},
          open("model/features.json", "w"), indent=2)
print("\nModel saved to model/abalone_ann.pt, scaler saved to model/scaler.pkl")
