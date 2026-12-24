import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

df = pd.read_csv("data/processed/engineered_used_cars.csv")

features = [
    "brand", "model", "body_type",
    "manufacturing_year", "kilometres_driven",
    "fuel_type", "transmission", "owner_count",
    "engine_cc", "registration_city",
    "registration_state", "km_per_year",
    "owner_category"
]

X = df[features]
y = df["listed_price_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

numerical = X.select_dtypes(include=["number"]).columns.tolist()
categorical = X.select_dtypes(include=["object"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numerical),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

xgb_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    ))
])

xgb_pipeline.fit(X_train, y_train)

predictions = xgb_pipeline.predict(X_test)

print("MAE:", round(np.mean(np.abs(y_test - predictions)), 2))

os.makedirs("models", exist_ok=True)

joblib.dump(xgb_pipeline, "models/xgboost_model.pkl")

print("XGBoost model retrained and saved successfully!")