# Which subscribers cancel, and when?

**Finding:** 55% of month-to-month customers with 6 months or less
of tenure had cancelled, compared with 27% of customers overall.

![Churn rate by tenure](churn_by_tenure.png)

**Recommendation:** Test extra support during the first 6 months,
such as a check-in, against a comparison group.

## Data and method
Public Telco Customer Churn dataset from Kaggle (7,043 customers).
I used SQL (SQLite) to compare churn by contract and tenure,
and Python (pandas, matplotlib) to run the queries and chart results.

## Prediction model
I trained a logistic regression model (scikit-learn) on 80% of
customers and tested it on the other 20%.

- Recall: 79 % (share of actual cancellations it caught)
- Precision: 49% (share of flagged customers who cancelled)

## Limits
This is a practice dataset showing one snapshot in time.
It shows who left, not why.

## How to run
1. Download the CSV from Kaggle into this folder.
2. `python -m pip install pandas matplotlib scikit-learn`
3. `python churn.py`
