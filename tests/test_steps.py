import pandas as pd
from pandas.testing import assert_frame_equal

from costcarbon import steps
from costcarbon.config import Settings
from costcarbon.storage import write_parquet
from fake_m5 import DAYS, everywhere, raw_subset


def settings_in(data_dir) -> Settings:
    # _env_file=None: tests must not depend on whatever is in the developer's .env.
    return Settings(_env_file=None, data_dir=data_dir)


def one_negative_sale() -> dict[tuple[str, str], list[float]]:
    sales = [1.0] * len(DAYS)
    sales[5] = -2.0
    return {("FOODS_1_001", "CA_1"): sales}


def test_clean_sales_that_pass_are_written_and_returned(tmp_path):
    settings = settings_in(tmp_path)
    write_parquet(raw_subset(everywhere("FOODS_1_001")), settings.paths.raw_sales)

    clean, failures = steps.clean_sales(settings)

    assert failures == {}
    assert_frame_equal(pd.read_parquet(settings.paths.clean_sales), clean)


def test_clean_sales_that_break_a_rule_are_never_written(tmp_path):
    settings = settings_in(tmp_path)
    clean_file = settings.paths.clean_sales

    write_parquet(raw_subset(one_negative_sale()), settings.paths.raw_sales)
    _, failures = steps.clean_sales(settings)
    assert list(failures) == ["no_negative_sales"]
    assert not clean_file.exists()

    # A good run, then a bad one: the bad run leaves the good file as it was.
    write_parquet(raw_subset(everywhere("FOODS_1_001")), settings.paths.raw_sales)
    steps.clean_sales(settings)
    last_good = clean_file.read_bytes()
    write_parquet(raw_subset(one_negative_sale()), settings.paths.raw_sales)
    _, failures = steps.clean_sales(settings)
    assert list(failures) == ["no_negative_sales"]
    assert clean_file.read_bytes() == last_good
