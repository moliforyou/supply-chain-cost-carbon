"""Settings and artifact locations: the single source of configuration.

Where it sits: every other module reads configuration from here and nowhere else.
In: environment variables and an optional .env file. Out: a `Settings` object, plus
`ArtifactPaths`, which names every file the pipeline writes and the API reads.

Why one module: the pipeline (Dagster) and the API (Ray Serve) run in different
processes, often started from different working directories. If each built its own
paths, a renamed file would break serving silently. Here the writer and the reader
share one definition, so "where is the latest forecast?" has exactly one answer.

Secrets come only from the environment or .env (git-ignored). `.env.example` lists
every variable without values.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import Field, NonNegativeFloat, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/costcarbon/config.py -> repo root. Relative paths resolve against this rather
# than the current working directory, because Ray workers and Dagster run processes
# do not inherit the cwd of the shell that launched them.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Small inputs committed to git, such as the emission factor file and its source note.
# Kept apart from `data_dir`: moving where generated artifacts go must not hide them.
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"

# Every emission factor and price index the emissions stage uses, one row each with its
# source. Only scripts/build_emission_factors.py writes it.
EMISSION_FACTORS_CSV = REFERENCE_DIR / "emission_factors.csv"
# The EPA supply chain factor file exactly as EPA published it, so the spend factors
# can be checked against their source even if EPA moves the file.
EPA_SUPPLY_CHAIN_CSV = (
    REFERENCE_DIR / "epa" / "SupplyChainGHGEmissionFactors_v1.3.0_NAICS_CO2e_USD2022.csv"
)


@dataclass(frozen=True)
class ArtifactPaths:
    """Where each pipeline stage keeps its outputs.

    Everything here is generated and lives under `data_dir`, which is git-ignored.
    Committed inputs live in `REFERENCE_DIR` instead. Each stage adds its file names
    here as it is built.
    """

    data_dir: Path

    @property
    def raw(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed(self) -> Path:
        return self.data_dir / "processed"

    @property
    def raw_sales(self) -> Path:
        return self.raw / "sales_subset.parquet"

    @property
    def clean_sales(self) -> Path:
        return self.processed / "clean_sales.parquet"

    @property
    def models(self) -> Path:
        return self.data_dir / "models"

    @property
    def reports(self) -> Path:
        return self.data_dir / "reports"

    @property
    def forecaster(self) -> Path:
        return self.models / "forecaster.pkl"

    @property
    def model_selection(self) -> Path:
        return self.reports / "model_selection.parquet"

    @property
    def demand_forecast(self) -> Path:
        return self.processed / "demand_forecast.parquet"

    @property
    def network(self) -> Path:
        return self.processed / "network.json"

    @property
    def plan_flows(self) -> Path:
        return self.processed / "plan_flows.parquet"

    @property
    def plan_summary(self) -> Path:
        return self.reports / "plan_summary.json"

    @property
    def emissions_estimate(self) -> Path:
        return self.reports / "emissions_estimate.json"

    @property
    def tradeoff_table(self) -> Path:
        return self.reports / "tradeoff.parquet"

    @property
    def tradeoff_chart(self) -> Path:
        return self.reports / "tradeoff.png"


class Settings(BaseSettings):
    """Runtime configuration. Override any field with a COSTCARBON_<FIELD> variable."""

    model_config = SettingsConfigDict(
        env_prefix="COSTCARBON_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    seed: int = 42

    # The M5 subset. 5 items x 3 categories x 10 stores = 150 store-item series: small
    # enough that forecasting and the LP stay fast on a laptop, large enough to show real
    # patterns. Two years of history lets weekly and yearly patterns repeat at least twice.
    items_per_category: PositiveInt = 5
    history_days: PositiveInt = 730

    # Days ahead to forecast, and the length of the backtest holdout. 28 is M5's own
    # horizon. Four whole weeks hold every weekday four times, and a month is the span a
    # distribution plan covers.
    forecast_horizon: PositiveInt = 28

    # When the optimizer stops: after this many seconds, or once the plan in hand is
    # proven within this fraction of the best possible plan (0.0001 = 0.01%), whichever
    # comes first. optimization/solver.py explains both. The base network solves to
    # proven optimality in well under a second, so neither limit binds today. They
    # bound the cost of a larger network or an API request.
    solver_time_limit_seconds: PositiveInt = 30
    solver_mip_gap: NonNegativeFloat = 1e-4

    # Internal carbon prices, USD per tonne CO2e, that the trade-off sweep plans at. The
    # first must be 0: every other plan is compared with the one that ignores carbon.
    # Chosen from the base network (seed 42): nothing moves until between 50 and 100,
    # rail takes more inbound freight through 200, a fourth DC opens between 200 and
    # 400, and nothing moves again until past 2,000. 800 is there to show that.
    carbon_prices_usd_per_t: tuple[NonNegativeFloat, ...] = (0, 50, 100, 200, 400, 800)

    # Read from the bare name CLIMATIQ_API_KEY (no prefix) because that is the name the
    # Climatiq docs use. SecretStr keeps the key out of logs and reprs.
    climatiq_api_key: SecretStr | None = Field(default=None, validation_alias="CLIMATIQ_API_KEY")

    @field_validator("data_dir")
    @classmethod
    def _anchor_to_project_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @field_validator("climatiq_api_key", mode="before")
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        # A copied .env.example leaves `CLIMATIQ_API_KEY=` blank. Treat that as "no key"
        # so the offline EPA path stays the default instead of failing at request time.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def paths(self) -> ArtifactPaths:
        return ArtifactPaths(self.data_dir)


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings, read once. Tests build `Settings(...)` directly instead."""
    return Settings()
