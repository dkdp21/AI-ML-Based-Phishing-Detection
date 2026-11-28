import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

base = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(base, "..", "Dataset", "dataset.csv")
result_path = os.path.join(base, "..", "Results")

os.makedirs(result_path, exist_ok=True)

data = pd.read_csv(data_path)

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel:", name)
    print("Accuracy:", accuracy * 100, "%")
    print(classification_report(y_test, predictions))

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        os.path.join(result_path, filename)
    )

    with open(
        os.path.join(result_path, "model_results.txt"),
        "a"
    ) as f:
        f.write(f"\n{name}: {accuracy * 100:.2f}%\n")

print("\nModel Training Completed!")