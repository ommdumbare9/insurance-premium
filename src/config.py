"""Central configuration: paths, constants and feature lists."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "insurance.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TARGET = "insurance_premium_category"
CLASSES = ["Low", "Medium", "High"]

# Cities treated as Tier-1 (metro). Everything else is Tier-2 or Tier-3.
TIER_1_CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune",
]
TIER_2_CITIES = [
    "Jaipur", "Chandigarh", "Indore", "Lucknow", "Patna", "Ranchi", "Visakhapatnam",
    "Coimbatore", "Bhopal", "Nagpur", "Vadodara", "Surat", "Nashik", "Kanpur",
]
OCCUPATIONS = [
    "retired", "freelancer", "student", "government_job",
    "business_owner", "unemployed", "private_job",
]

# Raw columns supplied by the client
RAW_FEATURES = ["age", "weight", "height", "income_lpa", "smoker", "city", "occupation"]

# Engineered columns (see src/features.py)
NUMERIC_FEATURES = ["bmi", "age", "income_lpa"]
CATEGORICAL_FEATURES = ["age_group", "lifestyle_risk", "city_tier", "occupation"]
