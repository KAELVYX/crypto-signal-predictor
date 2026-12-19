"""Train the model on your own computer instead of in the browser.

pip install scikit-learn pandas numpy pyarrow joblib huggingface_hub
python train_local.py
"""
import json

import core

frames, sha = core.load_binance()
results, models, chosen = core.run(frames, sha)
with open("model.joblib", "wb") as f:
    f.write(core.export_model(models[chosen], chosen))
with open("results.json", "w") as f:
    f.write(core.to_json(results))
print("chosen:", chosen, "test accuracy:", results["test"][chosen]["accuracy"])
print("baselines:", results["baselines"])
