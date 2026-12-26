# This project was built with guidance from Claude (Anthropic),
# which I used for explanations, code suggestions, and code review.
# I ran, tested, and adapted the code myself.

import pandas as pd
import matplotlib.pyplot as plt

COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
FEATURES = COLUMNS[:-1]
FAKE_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def main():
    pd.set_option("display.max_columns", None)
    data = pd.read_csv("diabetes.csv", header=None, names=COLUMNS)
    print(data.head())
    print(data.shape)

    # Count the impossible zeros (these are really missing values)
    for col in FAKE_ZERO_COLUMNS:
        zero_count = (data[col] == 0).sum()
        print(col, "has", zero_count, "zeros")

    # Replace the zeros with the median of each column
    for col in FAKE_ZERO_COLUMNS:
        data[col] = data[col].replace(0, float("nan"))
        data[col] = data[col].fillna(data[col].median())
    print(data.describe())

    # Compare average values of diabetic and non-diabetic patients
    averages = data.groupby("Outcome")[FEATURES].mean()
    print(averages)

    averages.T.plot(kind="bar", figsize=(10, 6))
    plt.title("Average of each feature: Non-diabetic (0) vs Diabetic (1)")
    plt.ylabel("Average value")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("feature_averages.png")
    plt.show()


if __name__ == "__main__":
    main()
