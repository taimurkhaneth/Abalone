import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42

COLS = ["Sex", "Length", "Diameter", "Height", "Whole_weight",
        "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings"]
df = pd.read_csv("data/abalone.data", header=None, names=COLS)
df = df[df["Height"] > 0].reset_index(drop=True)
df = pd.get_dummies(df, columns=["Sex"], dtype=float)
X = df.drop(columns="Rings").values.astype(np.float32)
y = df["Rings"].values.astype(np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=SEED)
scaler = StandardScaler().fit(X_tr)
t = lambda a: torch.tensor(a, dtype=torch.float32)
X_tr, X_val, X_te = t(scaler.transform(X_tr)), t(scaler.transform(X_val)), t(scaler.transform(X_test))
y_tr, y_val = t(y_tr), t(y_val)

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
LOSSES = {"MSE": nn.MSELoss, "MAE": nn.L1Loss, "Huber": nn.HuberLoss}
OPTIMIZERS = {"SGD": lambda p: torch.optim.SGD(p, lr=0.01),
              "RMSprop": lambda p: torch.optim.RMSprop(p, lr=0.001),
              "Adam": lambda p: torch.optim.Adam(p, lr=0.001)}

def run_experiment(activation, loss_name, opt_name, epochs=100, batch=32):
    torch.manual_seed(SEED)
    act = ACTIVATIONS[activation]
    model = nn.Sequential(nn.Linear(X_tr.shape[1], 64), act(),
                          nn.Linear(64, 32), act(),
                          nn.Linear(32, 1))
    loss_fn, opt = LOSSES[loss_name](), OPTIMIZERS[opt_name](model.parameters())
    mse = nn.MSELoss()
    val_curve = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(X_tr[idx]), y_tr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_curve.append(mse(model(X_val), y_val).item())
    with torch.no_grad():
        pred = model(X_te).numpy()
    m = mean_squared_error(y_test, pred)
    return {"Activation": activation, "Loss": loss_name, "Optimizer": opt_name,
            "Test MSE": round(m, 4), "Test RMSE": round(float(np.sqrt(m)), 4),
            "Test MAE": round(mean_absolute_error(y_test, pred), 4),
            "Test R2": round(r2_score(y_test, pred), 4)}, val_curve

results, curves = [], {}
groups = {
    "A. Activation functions (loss=MSE, optimizer=Adam)": [(a, "MSE", "Adam") for a in ACTIVATIONS],
    "B. Loss functions (activation=ReLU, optimizer=Adam)": [("relu", l, "Adam") for l in LOSSES],
    "C. Optimizers (activation=ReLU, loss=MSE)": [("relu", "MSE", o) for o in OPTIMIZERS],
}
for title, configs in groups.items():
    print("\n" + title)
    for cfg in configs:
        res, curve = run_experiment(*cfg)
        curves[cfg] = curve
        results.append(dict(Experiment=title[0], **res))
        print("  %-8s %-6s %-8s -> MSE=%.4f  RMSE=%.4f  MAE=%.4f  R2=%.4f" % (
            *cfg, res["Test MSE"], res["Test RMSE"], res["Test MAE"], res["Test R2"]))

table = pd.DataFrame(results)
pd.set_option("display.width", 200)
print("\n================ COMPARISON TABLE ================")
print(table.to_string(index=False))
table.to_csv("outputs/q2_results.csv", index=False)

best = table.sort_values("Test RMSE").iloc[0]
print("\nBest configuration: activation=%s, loss=%s, optimizer=%s  (RMSE=%.4f, R2=%.4f)" % (
    best["Activation"], best["Loss"], best["Optimizer"], best["Test RMSE"], best["Test R2"]))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for i, (title, configs) in enumerate(groups.items()):
    for cfg in configs:
        label = {0: cfg[0], 1: cfg[1], 2: cfg[2]}[i]
        ax[i].plot(curves[cfg], label=label)
    ax[i].set_title(title.split("(")[0].strip()[3:] + " - validation MSE")
    ax[i].set_xlabel("Epoch"); ax[i].set_ylabel("Validation MSE"); ax[i].set_ylim(3, 9); ax[i].legend()
plt.tight_layout(); plt.savefig("outputs/q2_validation_curves.png", dpi=130)

plt.figure(figsize=(10, 4.5))
lbl = table["Activation"] + " / " + table["Loss"] + " / " + table["Optimizer"]
plt.barh(lbl, table["Test RMSE"], color="#4a7ab7")
plt.xlabel("Test RMSE (lower is better)"); plt.title("Test RMSE of every configuration")
plt.gca().invert_yaxis(); plt.tight_layout(); plt.savefig("outputs/q2_rmse_bar.png", dpi=130)
