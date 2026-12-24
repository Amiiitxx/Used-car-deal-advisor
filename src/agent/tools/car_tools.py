"""Core ML valuation and financial calculation tools for AutoAdvisor AI."""

from datetime import datetime
from functools import lru_cache
import logging
import math
from typing import Any, Optional

import joblib
import pandas as pd

from configs.settings import (
    BRAND_ALIASES,
    CATEGORICAL_FIELDS,
    MODEL_FEATURES,
    OWNER_CATEGORY_MAP,
    PROCESSED_DATA_PATH,
    VALID_FUEL_TYPES,
    XGBOOST_MODEL_PATH,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_model():
    """Lazily load and cache the trained XGBoost pipeline from an absolute path."""
    if not XGBOOST_MODEL_PATH.exists():
        logger.error("Trained model file not found at %s", XGBOOST_MODEL_PATH)
        raise FileNotFoundError("Prediction model artifact is unavailable.")
    try:
        return joblib.load(XGBOOST_MODEL_PATH)
    except Exception as exc:
        logger.exception("Failed to load XGBoost model from %s", XGBOOST_MODEL_PATH)
        raise RuntimeError("Unable to load prediction model.") from exc


def _normalize_categorical(field: str, value: Any, allowed: tuple[str, ...]) -> str:
    """Validate and canonicalize a categorical feature against the training dataset."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field}' must be a non-empty string.")

    cleaned = value.strip()
    if field == "brand":
        cleaned = BRAND_ALIASES.get(cleaned.lower(), cleaned)

    lookup = {item.lower(): item for item in allowed}
    canonical = lookup.get(cleaned.lower())
    if canonical is None:
        raise ValueError(
            f"Unsupported {field} '{value}'. Allowed values: {', '.join(allowed)}."
        )
    return canonical


def _validate_positive_finite(name: str, value: Any, *, allow_zero: bool = False) -> float:
    """Ensure a numeric input is finite and positive (or non-negative if allow_zero)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a valid number.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be a finite number.")
    if allow_zero:
        if num < 0:
            raise ValueError(f"'{name}' cannot be negative.")
    elif num <= 0:
        raise ValueError(f"'{name}' must be greater than zero.")
    return num


def validate_car_data(car_data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize car feature inputs to match the trained pipeline schema."""
    if not isinstance(car_data, dict) or not car_data:
        raise ValueError("Car data must be a non-empty dictionary.")

    missing = [feat for feat in MODEL_FEATURES if feat not in car_data]
    if missing:
        raise ValueError(f"Missing required car features: {', '.join(missing)}.")

    validated: dict[str, Any] = {}

    for field, allowed in CATEGORICAL_FIELDS.items():
        validated[field] = _normalize_categorical(field, car_data[field], allowed)

    year = _validate_positive_finite("manufacturing_year", car_data["manufacturing_year"])
    if not (1990 <= year <= 2030):
        raise ValueError("'manufacturing_year' must be between 1990 and 2030.")
    validated["manufacturing_year"] = int(year)

    validated["kilometres_driven"] = _validate_positive_finite(
        "kilometres_driven", car_data["kilometres_driven"], allow_zero=True
    )

    owner_count = _validate_positive_finite("owner_count", car_data["owner_count"])
    if int(owner_count) not in (1, 2, 3, 4):
        raise ValueError("'owner_count' must be 1, 2, 3, or 4.")
    validated["owner_count"] = int(owner_count)

    validated["engine_cc"] = _validate_positive_finite("engine_cc", car_data["engine_cc"])
    validated["km_per_year"] = _validate_positive_finite(
        "km_per_year", car_data["km_per_year"], allow_zero=True
    )

    return {feat: validated[feat] for feat in MODEL_FEATURES}


def predict_car_price(car_data: dict[str, Any]) -> float:
    """Predict used-car fair price (INR) using the trained XGBoost pipeline."""
    validated = validate_car_data(car_data)
    input_df = pd.DataFrame([validated], columns=list(MODEL_FEATURES))
    model = get_model()
    prediction = model.predict(input_df)[0]
    return round(float(prediction), 2)


def evaluate_deal(listed_price: float, predicted_price: float) -> dict[str, Any]:
    """Evaluate a listed price against the model-predicted price."""
    listed = _validate_positive_finite("listed_price", listed_price)
    predicted = _validate_positive_finite("predicted_price", predicted_price)

    difference = predicted - listed
    percentage = (difference / predicted) * 100

    if percentage >= 10:
        status = "GOOD DEAL"
    elif percentage >= -5:
        status = "FAIR DEAL"
    else:
        status = "OVERPRICED"

    return {
        "status": status,
        "difference": round(difference, 2),
        "percentage": round(percentage, 2),
    }


def calculate_emi(
    price: float,
    down_payment: float,
    interest: float,
    years: int | float,
) -> float:
    """Calculate monthly EMI (INR), safely handling 0% interest and invalid inputs."""
    car_price = _validate_positive_finite("price", price)
    dp = _validate_positive_finite("down_payment", down_payment, allow_zero=True)
    annual_rate = _validate_positive_finite("interest", interest, allow_zero=True)
    tenure_years = _validate_positive_finite("years", years)

    if dp >= car_price:
        raise ValueError("'down_payment' must be less than 'price'.")

    loan = car_price - dp
    months = tenure_years * 12

    if annual_rate == 0:
        return round(loan / months, 2)

    monthly_rate = annual_rate / (12 * 100)
    factor = (1 + monthly_rate) ** months
    emi = (loan * monthly_rate * factor) / (factor - 1)

    return round(float(emi), 2)


def calculate_emi_details(
    price: float,
    down_payment: float,
    interest: float,
    years: int | float,
) -> dict[str, Any]:
    """Calculate EMI and return a JSON-serializable structured breakdown dict."""
    emi = calculate_emi(price, down_payment, interest, years)
    car_price = float(price)
    dp = float(down_payment)
    loan = car_price - dp
    months = int(round(float(years) * 12))
    total_payment = round(emi * months, 2)
    total_interest = round(max(total_payment - loan, 0.0), 2)

    return {
        "car_price_inr": round(car_price, 2),
        "down_payment_inr": round(dp, 2),
        "loan_amount_inr": round(loan, 2),
        "annual_interest_rate_percent": round(float(interest), 2),
        "tenure_years": float(years) if isinstance(years, float) and not years.is_integer() else int(years),
        "tenure_months": months,
        "monthly_emi_inr": emi,
        "total_payment_inr": total_payment,
        "total_interest_inr": total_interest,
        "data_source": "deterministic_emi_formula",
    }


# Default Indian reference fuel prices (INR/unit) and typical mileage (km/unit)
_FUEL_DEFAULTS: dict[str, tuple[float, float, str]] = {
    "Petrol": (105.0, 16.0, "litre"),
    "Diesel": (95.0, 20.0, "litre"),
    "CNG": (85.0, 24.0, "kg"),
    "Electric": (8.0, 7.0, "kWh"),
}


def calculate_fuel_cost(
    monthly_km: float,
    fuel_type: str,
    mileage_kmpl: Optional[float] = None,
    fuel_price_per_unit: Optional[float] = None,
) -> dict[str, Any]:
    """Calculate deterministic monthly and annual fuel cost in INR."""
    km = _validate_positive_finite("monthly_km", monthly_km, allow_zero=True)
    canonical_fuel = _normalize_categorical("fuel_type", fuel_type, VALID_FUEL_TYPES)
    default_price, default_mileage, unit = _FUEL_DEFAULTS[canonical_fuel]

    eff_mileage = (
        _validate_positive_finite("mileage_kmpl", mileage_kmpl)
        if mileage_kmpl is not None
        else default_mileage
    )
    eff_price = (
        _validate_positive_finite("fuel_price_per_unit", fuel_price_per_unit)
        if fuel_price_per_unit is not None
        else default_price
    )

    cost_per_km = eff_price / eff_mileage
    monthly_cost = km * cost_per_km
    annual_cost = monthly_cost * 12

    return {
        "fuel_type": canonical_fuel,
        "monthly_km": round(km, 1),
        "mileage_km_per_unit": round(eff_mileage, 2),
        "unit": unit,
        "fuel_price_inr_per_unit": round(eff_price, 2),
        "cost_per_km_inr": round(cost_per_km, 2),
        "monthly_fuel_cost_inr": round(monthly_cost, 2),
        "annual_fuel_cost_inr": round(annual_cost, 2),
        "note": "Deterministic estimate using Indian reference fuel rates.",
    }


@lru_cache(maxsize=1)
def _load_dataset() -> pd.DataFrame:
    """Lazily load the processed synthetic used-car dataset."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError("Processed used-car dataset is unavailable.")
    return pd.read_csv(PROCESSED_DATA_PATH)


def _summarize_car_group(
    df: pd.DataFrame,
    brand: str,
    model: str,
    max_budget_inr: Optional[float] = None,
    fuel_type: Optional[str] = None,
) -> dict[str, Any]:
    """Summarize matching synthetic listings for a brand/model."""
    canon_brand = _normalize_categorical("brand", brand, CATEGORICAL_FIELDS["brand"])
    canon_model = _normalize_categorical("model", model, CATEGORICAL_FIELDS["model"])

    subset = df[
        (df["brand"].str.lower() == canon_brand.lower())
        & (df["model"].str.lower() == canon_model.lower())
    ]

    if fuel_type:
        canon_fuel = _normalize_categorical("fuel_type", fuel_type, VALID_FUEL_TYPES)
        subset = subset[subset["fuel_type"].str.lower() == canon_fuel.lower()]

    if max_budget_inr is not None:
        budget = _validate_positive_finite("max_budget_inr", max_budget_inr)
        subset = subset[subset["listed_price_inr"] <= budget]

    if subset.empty:
        return {
            "brand": canon_brand,
            "model": canon_model,
            "matching_listings": 0,
            "message": "No matching records found in the synthetic dataset for these filters.",
        }

    return {
        "brand": canon_brand,
        "model": canon_model,
        "matching_listings": int(len(subset)),
        "avg_price_inr": round(float(subset["listed_price_inr"].mean()), 2),
        "min_price_inr": round(float(subset["listed_price_inr"].min()), 2),
        "max_price_inr": round(float(subset["listed_price_inr"].max()), 2),
        "avg_kilometres": round(float(subset["kilometres_driven"].mean()), 0),
        "year_range": f"{int(subset['manufacturing_year'].min())}-{int(subset['manufacturing_year'].max())}",
        "available_fuels": sorted(subset["fuel_type"].dropna().unique().tolist()),
        "available_transmissions": sorted(subset["transmission"].dropna().unique().tolist()),
    }


def compare_cars(
    car_1_brand: str,
    car_1_model: str,
    car_2_brand: str,
    car_2_model: str,
    max_budget_inr: Optional[float] = None,
    fuel_type: Optional[str] = None,
) -> dict[str, Any]:
    """Compare two car models using the synthetic 6,500-row used-car dataset."""
    df = _load_dataset()
    summary_1 = _summarize_car_group(df, car_1_brand, car_1_model, max_budget_inr, fuel_type)
    summary_2 = _summarize_car_group(df, car_2_brand, car_2_model, max_budget_inr, fuel_type)

    return {
        "car_1": summary_1,
        "car_2": summary_2,
        "data_source": "synthetic_dataset_6500",
        "disclaimer": (
            "Comparison statistics are computed from the project's 6,500-row "
            "synthetic dataset, not live market listings."
        ),
    }


def predict_and_evaluate_car(
    brand: str,
    model: str,
    body_type: str,
    manufacturing_year: int,
    kilometres_driven: float,
    fuel_type: str,
    transmission: str,
    owner_count: int = 1,
    engine_cc: float = 1497.0,
    registration_city: str = "Kochi",
    registration_state: str = "Kerala",
    listed_price: Optional[float] = None,
) -> dict[str, Any]:
    """Predict fair price and optionally evaluate a listed price using XGBoost."""
    age = max(datetime.now().year - int(manufacturing_year), 1)
    owner_int = int(owner_count)
    if owner_int not in OWNER_CATEGORY_MAP:
        raise ValueError("'owner_count' must be 1, 2, 3, or 4.")

    car_data = {
        "brand": brand,
        "model": model,
        "body_type": body_type,
        "manufacturing_year": int(manufacturing_year),
        "kilometres_driven": float(kilometres_driven),
        "fuel_type": fuel_type,
        "transmission": transmission,
        "owner_count": owner_int,
        "engine_cc": float(engine_cc),
        "registration_city": registration_city,
        "registration_state": registration_state,
        "km_per_year": float(kilometres_driven) / age,
        "owner_category": OWNER_CATEGORY_MAP[owner_int],
    }

    predicted = predict_car_price(car_data)
    result: dict[str, Any] = {
        "predicted_price_inr": predicted,
        "car_specs": car_data,
        "data_source": "synthetic_xgboost_model",
        "disclaimer": "Experimental estimate trained on a synthetic dataset.",
    }

    if listed_price is not None:
        result["listed_price_inr"] = float(listed_price)
        result["deal_evaluation"] = evaluate_deal(listed_price, predicted)

    return result
