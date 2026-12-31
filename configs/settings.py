"""Centralized configuration and dataset schema constants for AutoAdvisor AI."""

from pathlib import Path

# Absolute project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "india_used_car_deal_advisor_6500.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "processed" / "engineered_used_cars.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
XGBOOST_MODEL_PATH: Path = MODELS_DIR / "xgboost_model.pkl"

ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

# Default Gemini model
DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"

# Exact feature order expected by the trained XGBoost pipeline
MODEL_FEATURES: tuple[str, ...] = (
    "brand",
    "model",
    "body_type",
    "manufacturing_year",
    "kilometres_driven",
    "fuel_type",
    "transmission",
    "owner_count",
    "engine_cc",
    "registration_city",
    "registration_state",
    "km_per_year",
    "owner_category",
)

# Canonical categorical values from data/processed/engineered_used_cars.csv
VALID_BRANDS: tuple[str, ...] = (
    "Honda",
    "Hyundai",
    "Kia",
    "Mahindra",
    "Maruti Suzuki",
    "Renault",
    "Skoda",
    "Tata",
    "Toyota",
    "Volkswagen",
)

BRAND_ALIASES: dict[str, str] = {
    "maruti": "Maruti Suzuki",
}

VALID_MODELS: tuple[str, ...] = (
    "Alto K10",
    "Altroz",
    "Amaze",
    "Baleno",
    "Brezza",
    "Carens",
    "City",
    "Creta",
    "Dzire",
    "Etios",
    "Fortuner",
    "Glanza",
    "Grand i10 Nios",
    "Innova Crysta",
    "Jazz",
    "Kiger",
    "Kushaq",
    "Kwid",
    "Nexon",
    "Polo",
    "Punch",
    "Rapid",
    "Scorpio",
    "Seltos",
    "Slavia",
    "Sonet",
    "Swift",
    "Taigun",
    "Thar",
    "Tiago",
    "Triber",
    "Vento",
    "Venue",
    "Verna",
    "WR-V",
    "Wagon R",
    "XUV300",
    "XUV500",
    "i20",
)

VALID_BODY_TYPES: tuple[str, ...] = (
    "Hatchback",
    "MUV",
    "SUV",
    "Sedan",
)

VALID_FUEL_TYPES: tuple[str, ...] = (
    "CNG",
    "Diesel",
    "Electric",
    "Petrol",
)

VALID_TRANSMISSIONS: tuple[str, ...] = (
    "Automatic",
    "Manual",
)

VALID_OWNER_CATEGORIES: tuple[str, ...] = (
    "First Owner",
    "Fourth Owner",
    "Second Owner",
    "Third Owner",
)

OWNER_CATEGORY_MAP: dict[int, str] = {
    1: "First Owner",
    2: "Second Owner",
    3: "Third Owner",
    4: "Fourth Owner",
}

VALID_CITIES: tuple[str, ...] = (
    "Ahmedabad",
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Jaipur",
    "Kochi",
    "Kozhikode",
    "Lucknow",
    "Mumbai",
    "Pune",
    "Thiruvananthapuram",
)

VALID_STATES: tuple[str, ...] = (
    "Delhi",
    "Gujarat",
    "Karnataka",
    "Kerala",
    "Maharashtra",
    "Rajasthan",
    "Tamil Nadu",
    "Telangana",
    "Uttar Pradesh",
)

CATEGORICAL_FIELDS: dict[str, tuple[str, ...]] = {
    "brand": VALID_BRANDS,
    "model": VALID_MODELS,
    "body_type": VALID_BODY_TYPES,
    "fuel_type": VALID_FUEL_TYPES,
    "transmission": VALID_TRANSMISSIONS,
    "owner_category": VALID_OWNER_CATEGORIES,
    "registration_city": VALID_CITIES,
    "registration_state": VALID_STATES,
}
