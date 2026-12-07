import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score,mean_squared_error    
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("G3.csv")
df = df[df["revenue_currency"] == "USD"].dropna(subset=["revenue"])

numeric = [
    "employees",
    "legal_units_count",
    "direct_subsidiaries_count",
    "max_hierarchy_depth",
]
categorical = [
    "company_type",
    "enterprise_group_jurisdiction",
    "is_standalone_entity",
]

X = df[numeric + categorical]
y = df["revenue"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)
predicted = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predicted))
print("R²:", r2_score(y_test, predicted))

joblib.dump(model, "enterprise_revenue_model.joblib")
print("Model saved.")