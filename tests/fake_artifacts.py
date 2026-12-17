"""The files the API reads, built in code and written where `Settings.paths` says."""

import pandas as pd

from costcarbon.config import Settings
from costcarbon.forecasting.forecaster import Forecaster
from costcarbon.storage import write_bytes, write_parquet
from fake_network import network
from fake_sales import clean_sales

# 30 days from 2016-01-01, so the last observed day is 2016-01-30.
SALES = clean_sales(
    {
        ("FOODS_1_001", "CA_1"): [0.0, 0.0, 3.0, 0.0, 1.0] * 6,
        ("FOODS_1_001", "TX_1"): [2.0, 0.0] * 15,
        ("HOBBIES_1_001", "CA_1"): [0.0, 0.0, 0.0, 5.0, 0.0, 0.0] * 5,
    }
)
MODELS = {
    "FOODS_1_001_CA_1": "CrostonClassic",
    "FOODS_1_001_TX_1": "ADIDA",
    "HOBBIES_1_001_CA_1": "IMAPA",
}

# One factory, one DC, and a 400 km inbound lane by truck or rail. Per unit (one tonne),
# rail costs 6 USD more (fake_network's rates) and, with the committed EPA factors,
# emits about 46 kg less. So the plan ships by truck with no carbon price and switches
# to rail above about 130 USD/t.
NETWORK = network(
    factories={"F": 1e7},
    dcs={"DC": (1e7, 1000.0)},
    inbound={("F", "DC", "truck"): 400, ("F", "DC", "rail"): 400},
    outbound={("DC", "CA_1"): 50, ("DC", "TX_1"): 80},
    categories=("FOODS", "HOBBIES"),
    price=2.0,
)


def settings_in(data_dir) -> Settings:
    # No .env and no Climatiq key, so the factors come from the committed file offline.
    settings = Settings(_env_file=None, data_dir=data_dir)
    return settings.model_copy(update={"climatiq_api_key": None})


def write_artifacts(settings: Settings) -> None:
    """What `make pipeline` leaves for the API: the forecaster, its forecast, the network."""
    paths = settings.paths
    selection = pd.DataFrame({"unique_id": list(MODELS), "model": list(MODELS.values())})
    forecaster = Forecaster.fit(SALES, selection)
    forecaster.save(paths.forecaster)
    write_parquet(forecaster.predict_all(settings.forecast_horizon), paths.demand_forecast)
    write_bytes(NETWORK.model_dump_json().encode(), paths.network)
