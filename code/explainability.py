import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

base = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(base, "..", "Dataset", "dataset.csv")
model_path = os.path.join(base, "..", "Results", "random_forest.pkl")
result_path = os.path.join(base, "..", "Results")

data = pd.read_csv(data_path)

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = joblib.load(model_path)

explainer = shap.TreeExplainer(model)
explanation = explainer(X_test)

values = explanation.values

if values.ndim == 3:
    values = values[:, :, 1]

shap.summary_plot(
    values,
    X_test,
    show=False
)

plt.tight_layout()

plt.savefig(
    os.path.join(result_path, "shap_explanation.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

importance = pd.Series(
    abs(values).mean(axis=0),
    index=X.columns
).sort_values(ascending=False)

importance.to_csv(
    os.path.join(result_path, "shap_feature_importance.csv")
)

print("SHAP Explanation Generated Successfully!")
print(importance)