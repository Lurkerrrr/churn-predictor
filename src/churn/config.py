"""Project-wide configuration: paths, column definitions and run settings."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_COLUMNS: tuple[str, ...] = ("tenure", "MonthlyCharges", "TotalCharges")

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

# TotalCharges is ~tenure * MonthlyCharges (r = 0.9996), so it is excluded from model features
# by default to avoid multicollinearity. It is still validated, cleaned and used in the EDA.
EXCLUDED_FEATURES: tuple[str, ...] = ("TotalCharges",)

# Values that duplicate information already held in InternetService / PhoneService.
REDUNDANT_SERVICE_VALUES: tuple[str, ...] = ("No internet service", "No phone service")


@dataclass(frozen=True)
class ProjectPaths:
    """File-system locations used by the program. Immutable once created."""

    root: Path = PROJECT_ROOT

    @property
    def raw_data(self) -> Path:
        return self.root / "data" / "raw" / RAW_DATA_FILENAME

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def model_file(self) -> Path:
        return self.models_dir / "churn_model.joblib"

    @property
    def segmentation_file(self) -> Path:
        return self.models_dir / "segmentation.joblib"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"


@dataclass(frozen=True)
class Settings:
    """Run settings shared by all steps of the pipeline. Immutable once created."""

    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    paths: ProjectPaths = field(default_factory=ProjectPaths)
