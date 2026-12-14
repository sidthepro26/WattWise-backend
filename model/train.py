import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "electricity_bill_dataset.csv"

FEATURES = ["AirConditioner", "Fan", "Refrigerator", "Television", "Monitor", "Month"]
NAMES = ["ac", "fan", "fridge", "tv", "monitor", "month"]
TARGET = "MonthlyHours"  # this is actually units (kWh) per month

df = pd.read_csv(DATA)
X = df[FEATURES]
y = df[TARGET]
print(f"{len(df)} rows")
print(X.describe().loc[["min", "max"]])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

print("\nR2: ", round(r2_score(y_test, pred), 3))
print("MAE:", round(mean_absolute_error(y_test, pred), 1), "units")

cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")
print("5 fold R2:", cv.round(3), "avg", round(cv.mean(), 3))

# refit on everything before exporting
model.fit(X, y)
coefs = {"intercept": round(float(model.intercept_), 3)}
for name, c in zip(NAMES, model.coef_):
    coefs[name] = round(float(c), 3)

out = Path(__file__).parent / "coefficients.json"
out.write_text(json.dumps(coefs, indent=2) + "\n")
print("\nsaved", out.name)
print(coefs)
