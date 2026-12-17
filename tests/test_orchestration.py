import dagster as dg
import pandas as pd
import pytest

from costcarbon import steps
from costcarbon.config import get_settings
from costcarbon.data.validate import RULES
from costcarbon.orchestration.definitions import clean_sales, defs, demand_forecast
from costcarbon.storage import write_parquet
from fake_m5 import DAYS, STORES, everywhere, raw_subset

PIPELINE = [
    "raw_sales",
    "clean_sales",
    "demand_forecast",
    "network_plan",
    "emissions_estimate",
    "tradeoff_report",
]


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point the assets' `get_settings()` at an empty data dir for one test."""
    monkeypatch.setenv("COSTCARBON_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_the_graph_is_the_six_steps_each_after_what_it_reads():
    upstream = {
        spec.key.to_user_string(): {dep.asset_key.to_user_string() for dep in spec.deps}
        for spec in defs.resolve_all_asset_specs()
    }

    assert upstream == {
        "raw_sales": set(),
        "clean_sales": {"raw_sales"},
        "demand_forecast": {"clean_sales"},
        "network_plan": {"demand_forecast"},
        "emissions_estimate": {"network_plan"},
        # Reads the network and the forecast, and runs after the base estimate.
        "tradeoff_report": {"demand_forecast", "network_plan", "emissions_estimate"},
    }


def test_clean_sales_has_one_blocking_check_per_validation_rule():
    checks = {spec.name: spec for spec in clean_sales.check_specs}

    assert list(checks) == list(RULES)
    assert all(spec.blocking for spec in checks.values())


def test_the_schedule_runs_every_asset_daily_and_starts_on():
    schedule = defs.resolve_schedule_def("pipeline_schedule")
    job = defs.resolve_job_def(schedule.job_name)

    assert schedule.cron_schedule == "0 6 * * *"
    assert schedule.execution_timezone == "UTC"
    assert schedule.default_status == dg.DefaultScheduleStatus.RUNNING
    assert {key.to_user_string() for key in job.asset_layer.executable_asset_keys} == set(PIPELINE)


def checks_passed(result: dg.ExecuteInProcessResult) -> dict[str, bool]:
    return {check.check_name: check.passed for check in result.get_asset_check_evaluations()}


def test_a_failed_rule_fails_the_run_keeps_the_last_good_file_and_skips_downstream(data_dir):
    paths = get_settings().paths
    write_parquet(pd.DataFrame({"last": ["good"]}), paths.clean_sales)
    last_good = paths.clean_sales.read_bytes()
    one_negative = [1.0] * len(DAYS)
    one_negative[5] = -2.0
    write_parquet(raw_subset({("FOODS_1_001", "CA_1"): one_negative}), paths.raw_sales)

    result = dg.materialize([clean_sales, demand_forecast], raise_on_error=False)

    assert not result.success
    assert checks_passed(result) == {name: name != "no_negative_sales" for name in RULES}
    assert paths.clean_sales.read_bytes() == last_good
    assert result.get_asset_materialization_events() == []
    # The in-process executor never starts a step whose upstream failed.
    assert result.is_node_untouched("demand_forecast")


def test_clean_sales_that_pass_every_rule_are_written(data_dir):
    paths = get_settings().paths
    write_parquet(raw_subset(everywhere("FOODS_1_001")), paths.raw_sales)

    result = dg.materialize([clean_sales])

    assert result.success
    assert checks_passed(result) == dict.fromkeys(RULES, True)
    assert len(pd.read_parquet(paths.clean_sales)) == len(STORES) * len(DAYS)


def test_with_the_schema_wrong_the_other_rules_show_as_not_run(data_dir, monkeypatch):
    # Cleaning always yields the schema today, so a schema failure is staged here.
    def wrong_schema(settings):
        return pd.DataFrame(), {"expected_columns": "missing unique_id"}

    monkeypatch.setattr(steps, "clean_sales", wrong_schema)

    result = dg.materialize([clean_sales], raise_on_error=False)

    problems = {
        check.check_name: check.metadata["problem"].value
        for check in result.get_asset_check_evaluations()
    }
    assert not result.success
    assert checks_passed(result) == dict.fromkeys(RULES, False)
    assert problems == {
        name: "missing unique_id"
        if name == "expected_columns"
        else "not run: the schema check failed"
        for name in RULES
    }
