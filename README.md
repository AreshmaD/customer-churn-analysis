# Customer Churn Analysis: Which subscribers cancel, and when?

**Finding:** 55% of month-to-month customers with 6 months or less
of tenure had cancelled, compared with 27% of customers overall.

![Churn rate by tenure](churn_by_tenure.png)

**Recommendation:** Test extra support during the first 6 months,
such as a check-in, against a comparison group.

## Data
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),
a public practice dataset from Kaggle (7,043 customers).

## Method
1. Used SQL (SQLite) to compare churn by contract type and tenure.
2. Used Python (pandas, matplotlib) to run the queries and chart results.
3. Trained a logistic regression model (scikit-learn) on 80% of
   customers and tested it on the other 20%.

## Churn by contract type
| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | 42.7% |
| One year | 1,473 | 11.3% |
| Two year | 1,695 | 2.8% |

## Model vs. simple rule (same 1,409 test customers)
| Approach | Customers flagged | Recall | Precision |
|---|---|---|---|
| Flag all month-to-month | 773 | 88% | 43% |
| Logistic regression | 596 | 79% | 49% |

*Recall* is the share of actual cancellations caught.
*Precision* is the share of flagged customers who cancelled.

The model flags 177 fewer customers but misses about 37 more
cancellations. I would use the simple rule for low-cost outreach
and the model when each contact is expensive.

## Limits
- This is a practice dataset showing one snapshot in time.
- It shows who left, not why.
- Longer contracts are linked to lower churn, but this does not
  prove that they cause it.

## How to run
1. Download the CSV from Kaggle and put it in this folder.
2. Run `python -m pip install pandas matplotlib scikit-learn`
3. Run `python churn.py`
