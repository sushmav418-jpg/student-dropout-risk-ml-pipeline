"""
mlflow_predict.py
─────────────────
Load a registered Production model from MLflow and run predictions.

Usage:
    python mlflow_predict.py
"""

import mlflow
import mlflow.pyfunc
import pandas as pd
import json

# ── Config ──────────────────────────────────────────────────────────────────
TRACKING_URI = "http://localhost:5000"
MODEL_NAME   = "iris_classifier"
STAGE        = "Production"        # or "Staging" / "models:/iris_classifier/1"

CLASS_NAMES  = ['setosa', 'versicolor', 'virginica']

# ── Setup ───────────────────────────────────────────────────────────────────
mlflow.set_tracking_uri(TRACKING_URI)

# ── Load model ───────────────────────────────────────────────────────────────
print(f"📦 Loading '{MODEL_NAME}' [{STAGE}] from {TRACKING_URI}...")
model = mlflow.pyfunc.load_model(model_uri=f"models:/{MODEL_NAME}/{STAGE}")
print("✅ Model loaded!\n")

# ── Sample data ──────────────────────────────────────────────────────────────
samples = pd.DataFrame({
    'sepal length (cm)': [5.1, 6.3, 4.7, 7.2, 5.8],
    'sepal width (cm)' : [3.5, 2.9, 3.2, 3.6, 2.7],
    'petal length (cm)': [1.4, 5.6, 1.3, 6.1, 5.1],
    'petal width (cm)' : [0.2, 1.8, 0.2, 2.5, 1.9]
})

# ── Predict ──────────────────────────────────────────────────────────────────
predictions = model.predict(samples)

print("📝 Predictions:")
print("─" * 55)
for i, (pred, (_, row)) in enumerate(zip(predictions, samples.iterrows())):
    print(f"  Sample {i+1}: {CLASS_NAMES[pred]:12s} | "
          f"sl={row['sepal length (cm)']:.1f}  "
          f"sw={row['sepal width (cm)']:.1f}  "
          f"pl={row['petal length (cm)']:.1f}  "
          f"pw={row['petal width (cm)']:.1f}")

print("─" * 55)
print(f"\n✅ {len(predictions)} predictions made using {MODEL_NAME}/{STAGE}")

# ── Simulate REST API payload ─────────────────────────────────────────────
print("\n📡 Equivalent REST API call:")
payload = {
    "dataframe_split": {
        "columns": list(samples.columns),
        "data": samples.values.tolist()
    }
}
print(f"  POST http://localhost:1234/invocations")
print(f"  Body: {json.dumps(payload, indent=2)[:300]}...")
print("""
  To start the REST server:
    mlflow models serve -m 'models:/iris_classifier/Production' --port 1234
""")