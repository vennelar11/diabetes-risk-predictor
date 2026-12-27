# Diabetes Risk Predictor for Women
#### Video Demo: https://youtu.be/4IqAVZTlpJE
#### Description:

## Overview

My project is a Diabetes Risk Predictor for Women. I used the Pima Indians Diabetes Database to train a model. The database contains records of 768 patients with 8 health measurements each, which together help show whether a person is at risk of diabetes. The user types in their 8 health measurements and receives an estimated risk of diabetes as a percentage.

## Files

- `explore.py`: the analysis script.
- `project.py`: the main program.
- `diabetes.csv`: the dataset (768 rows, 8 health measurements plus an Outcome column).
- `feature_averages.png`: the chart created by `explore.py`.

### explore.py

This file counts the fake zeros in the dataset. In columns like Glucose, BloodPressure, SkinThickness, Insulin and BMI, a value of 0 is impossible for a living person, so it really means the value is missing. The script cleans the data by replacing each zero with the median of its column. It then makes a bar chart comparing the average value of each health factor for diabetic and non-diabetic patients, which gives a clear picture of how the two groups differ. The chart is saved as `feature_averages.png`.

### project.py

This is the main working tool of the project. It contains four key functions:

- `load_and_clean_data`: loads the data from the CSV file, names the columns, and replaces the impossible zeros with medians, so the data is neat and ready to use.
- `train_model`: trains the model on the dataset (80% for learning, 20% held back for testing), prints the accuracy and detailed results, and returns the trained model.
- `ask_number`: makes sure the user's input is valid. It keeps asking until the user types a proper number.
- `main`: runs the whole program. It first calls `load_and_clean_data` to get the neatly formatted data, then `train_model` to prepare the model. After that it asks the user for the 8 health measurement values, and this is where the risk prediction happens and the estimated risk is printed.

## Design Choices

**Using the median.** I chose the median to fill the impossible zeros because a few extreme values can distort the average, while the median stays steady. The number of missing values differed a lot between columns: Insulin was missing for 374 of 768 patients, SkinThickness for 227, BloodPressure for 35, BMI for 11, and Glucose for 5. Because so many Insulin values were filled with the same number, many rows now share one value, which limits how much the model can learn from that column.

**Using logistic regression.** I chose logistic regression because it gives a probability instead of just yes or no, which suits a risk percentage. With plain logistic regression, the model reached 75.3% accuracy on the 154 held-back patients. It caught 34 of the 55 diabetic patients (62% recall), missed 21, and raised 17 false alarms.

**Using balanced class weights.** I then added `class_weight="balanced"` after comparing the two versions. With this setting, accuracy dropped to 70.1%, but the model caught 39 of 55 diabetic patients (71% recall) and missed only 16, at the cost of 30 false alarms. For a health screening tool, more than accuracy, what mattered was catching more diabetic patients. A false alarm only means an extra check-up, while a missed case means someone loses an early warning. So I kept the balanced version.

## Limitations

The model has limitations because of missing data in health measurements like Insulin and SkinThickness, and it still misses some diabetic cases (about 3 in 10 in my test). It is trained only on women aged 21 and older, so it should not be used for men, younger people, or other populations. This model is just a screening aid and not a medical diagnosis. Anyone worried about their health should see a doctor.

## How to Run

1. Install the required packages: `pip install pandas matplotlib scikit-learn`
2. Keep `diabetes.csv` in the same folder as the code.
3. Run `python explore.py` to see the data analysis and the chart.
4. Run `python project.py` and type in the 8 health measurements when asked: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, and Age. You will get your estimated risk as a percentage.

## Use of AI

I used Claude (Anthropic) for explanations, code suggestions, and code review while building this project. I ran, tested, and adapted the code myself.
