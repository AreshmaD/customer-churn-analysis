import sqlite3
import pandas as pd 
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).parent
print("CSV files found:", [f.name for f in folder.glob("*.csv")])

df = pd.read_csv(folder / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
conn = sqlite3.connect("churn.db")
df.to_sql("customers", conn, if_exists="replace", index=False)

query = """
SELECT Contract,
       COUNT(*) AS customers,
       ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) * 100, 1) AS churn_pct
FROM customers
GROUP BY Contract
ORDER BY churn_pct DESC;
"""

print(df.shape)
print(pd.read_sql(query, conn))

query2 = """
SELECT Contract,
       CASE
         WHEN tenure <= 6 THEN '1) 0-6 months'
         WHEN tenure <= 12 THEN '2) 7-12 months'
         WHEN tenure <= 24 THEN '3) 13-24 months'
         ELSE '4) 25+ months'
       END AS tenure_group,
       COUNT(*) AS customers,
       ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END) * 100, 1) AS churn_pct
FROM customers
GROUP BY Contract, tenure_group
ORDER BY Contract, tenure_group;
"""

print(pd.read_sql(query2, conn))

result = pd.read_sql(query2, conn)
monthly = result[result["Contract"] == "Month-to-month"]
labels = ["0-6", "7-12", "13-24", "25+"]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, monthly["churn_pct"])
plt.bar_label(bars, fmt="%.1f%%")
plt.title("New monthly customers cancel most")
plt.xlabel("Tenure (months)")
plt.ylabel("Churn rate (%), month-to-month")
plt.tight_layout()
plt.savefig(folder / "churn_by_tenure.png", dpi=150)

# prediction model
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

text_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
num_cols = ["tenure", "MonthlyCharges"]

X = df[text_cols + num_cols]
y = (df["Churn"] == "Yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), text_cols),
        (StandardScaler(), num_cols),
    ),
    LogisticRegression(class_weight="balanced", max_iter=1000),
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Recall:", round(recall_score(y_test, pred), 2))
print("Precision:", round(precision_score(y_test, pred), 2))