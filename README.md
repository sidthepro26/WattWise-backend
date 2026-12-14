# WattWise ⚡

Predicts how many units (kWh) your home will use in a month, and roughly what the bill will be, based on the appliances you have and how long you run them.

Made for SDG 7 (Affordable and Clean Energy).

## How it works

- A linear regression model trained on 45,345 household records (household electricity bill dataset from Kaggle)
- Inputs: ACs, fan hours, fridge hours, TV hours, monitors, month
- R² = 0.54, MAE ≈ 71 units on the test set
- Every prediction is also checked against a simple physics estimate (power × hours)
- Star ratings, washing machine and "everything else" use BEE numbers since the dataset doesn't have them

The site also shows where your units go, ranks ways to save, and sizes a rooftop solar system for you.

## Run it

Website: just open `web/index.html` in a browser. No server needed.

Retrain the model:

```
pip install -r requirements.txt
python model/train.py
```

Put the dataset at `data/electricity_bill_dataset.csv` first. The script prints the scores and writes `model/coefficients.json`, then copy those numbers into the `MODEL` object at the top of `web/app.js`.

## Project structure

```
model/train.py           trains the model + exports coefficients
model/coefficients.json  the trained numbers
web/index.html           the page
web/style.css
web/app.js               prediction, bill, tips, solar
```

## Limitations

- The weights don't match real appliance wattages (fridge comes out way too high, AC too low), probably because the inputs are correlated
- Month is used as a plain number 1-12, so December gets the biggest boost even though summer is the real peak
- It's an estimate, real bills have fixed charges and taxes too
