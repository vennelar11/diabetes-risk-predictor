# This project was built with guidance from Claude (Anthropic),
# which I used for explanations, code suggestions, and code review.
# I ran, tested, and adapted the code myself.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
FEATURES = COLUMNS[:-1]
FAKE_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_and_clean_data():
    """Read the CSV and replace impossible zeros with each column's median."""
    data = pd.read_csv("diabetes.csv", header=None, names=COLUMNS)
    for col in FAKE_ZERO_COLUMNS:
        data[col] = data[col].replace(0, float("nan"))
        data[col] = data[col].fillna(data[col].median())
    return data


def train_model(data):
    """Train a logistic regression model and print how well it does."""
    X = data[FEATURES]
    y = data["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions))
    return model


def ask_number(question):
    """Keep asking until the user types a valid number."""
    while True:
        try:
            return float(input(question))
        except ValueError:
            print("Please type a number.")


def main():
    data = load_and_clean_data()
    model = train_model(data)

    print("\n--- Diabetes Risk Predictor ---")
    values = [ask_number(f"{name}: ") for name in FEATURES]

    person = pd.DataFrame([values], columns=FEATURES)
    risk = model.predict_proba(person)[0][1] * 100

    print(f"\nEstimated risk: {risk:.1f}%")
    print("This is a screening aid, not a medical diagnosis. Please see a doctor.")


if __name__ == "__main__":
    main()
