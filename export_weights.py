import json
import joblib
import numpy as np
import torch

state = torch.load("model/abalone_ann.pt")
np.savez("model/abalone_ann_weights.npz",
         W1=state["0.weight"].numpy(), b1=state["0.bias"].numpy(),
         W2=state["2.weight"].numpy(), b2=state["2.bias"].numpy(),
         W3=state["4.weight"].numpy(), b3=state["4.bias"].numpy())

scaler = joblib.load("model/scaler.pkl")
meta = json.load(open("model/features.json"))
meta["scaler_mean"] = scaler.mean_.tolist()
meta["scaler_scale"] = scaler.scale_.tolist()
json.dump(meta, open("model/features.json", "w"), indent=2)

for k, v in np.load("model/abalone_ann_weights.npz").items():
    print(k, v.shape)
print("Scaler mean :", np.round(scaler.mean_, 4))
print("Scaler scale:", np.round(scaler.scale_, 4))
