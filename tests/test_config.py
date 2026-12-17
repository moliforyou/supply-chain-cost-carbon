import pytest
from pydantic import ValidationError

from costcarbon.config import PROJECT_ROOT, REFERENCE_DIR, Settings


@pytest.fixture
def clean_env(monkeypatch):
    for name in (
        "CLIMATIQ_API_KEY",
        "COSTCARBON_DATA_DIR",
        "COSTCARBON_SEED",
        "COSTCARBON_ITEMS_PER_CATEGORY",
        "COSTCARBON_HISTORY_DAYS",
        "COSTCARBON_FORECAST_HORIZON",
        "COSTCARBON_SOLVER_TIME_LIMIT_SECONDS",
        "COSTCARBON_SOLVER_MIP_GAP",
        "COSTCARBON_CARBON_PRICES_USD_PER_T",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def make_settings(**overrides) -> Settings:
    # _env_file=None: tests must not depend on whatever is in the developer's .env.
    return Settings(_env_file=None, **overrides)


def test_defaults_run_offline(clean_env):
    settings = make_settings()
    assert settings.climatiq_api_key is None
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.seed == 42


def test_relative_data_dir_resolves_against_repo_root_not_cwd(clean_env, tmp_path):
    clean_env.chdir(tmp_path)
    clean_env.setenv("COSTCARBON_DATA_DIR", "elsewhere")
    assert make_settings().data_dir == PROJECT_ROOT / "elsewhere"


def test_absolute_data_dir_is_kept(clean_env, tmp_path):
    clean_env.setenv("COSTCARBON_DATA_DIR", str(tmp_path))
    settings = make_settings()
    assert settings.data_dir == tmp_path
    assert settings.paths.processed == tmp_path / "processed"


@pytest.mark.parametrize(
    "name",
    ["COSTCARBON_ITEMS_PER_CATEGORY", "COSTCARBON_HISTORY_DAYS", "COSTCARBON_FORECAST_HORIZON"],
)
def test_sizes_must_be_positive(clean_env, name):
    clean_env.setenv(name, "0")
    with pytest.raises(ValidationError):
        make_settings()


def test_solver_limits_default_and_reject_impossible_values(clean_env):
    settings = make_settings()
    assert settings.solver_time_limit_seconds == 30
    assert settings.solver_mip_gap == 1e-4

    # A zero gap is allowed: it asks for a proven optimum.
    clean_env.setenv("COSTCARBON_SOLVER_MIP_GAP", "0")
    assert make_settings().solver_mip_gap == 0
    clean_env.setenv("COSTCARBON_SOLVER_MIP_GAP", "-0.01")
    with pytest.raises(ValidationError):
        make_settings()
    clean_env.delenv("COSTCARBON_SOLVER_MIP_GAP")
    clean_env.setenv("COSTCARBON_SOLVER_TIME_LIMIT_SECONDS", "0")
    with pytest.raises(ValidationError):
        make_settings()


def test_carbon_prices_start_at_zero_and_read_a_json_list(clean_env):
    assert make_settings().carbon_prices_usd_per_t[0] == 0

    clean_env.setenv("COSTCARBON_CARBON_PRICES_USD_PER_T", "[0, 25, 75]")
    assert make_settings().carbon_prices_usd_per_t == (0, 25, 75)
    clean_env.setenv("COSTCARBON_CARBON_PRICES_USD_PER_T", "[0, -25]")
    with pytest.raises(ValidationError):
        make_settings()


def test_blank_climatiq_key_means_unset(clean_env):
    clean_env.setenv("CLIMATIQ_API_KEY", "   ")
    assert make_settings().climatiq_api_key is None


def test_climatiq_key_is_read_and_never_printed(clean_env):
    clean_env.setenv("CLIMATIQ_API_KEY", "sk-test-123")
    settings = make_settings()
    assert settings.climatiq_api_key.get_secret_value() == "sk-test-123"
    assert "sk-test-123" not in repr(settings)
    assert "sk-test-123" not in str(settings.model_dump())


def test_every_artifact_dir_lives_under_data_dir(clean_env):
    paths = make_settings().paths
    for name in ("raw", "processed", "models", "reports"):
        assert getattr(paths, name).parent == paths.data_dir, name


def test_committed_reference_dir_exists_in_the_repo():
    assert REFERENCE_DIR.is_dir()
    assert REFERENCE_DIR.is_relative_to(PROJECT_ROOT)


def test_env_example_has_no_secret_values_and_env_is_ignored():
    example = (PROJECT_ROOT / ".env.example").read_text()
    lines = [line for line in example.splitlines() if line.startswith("CLIMATIQ_API_KEY")]
    assert lines == ["CLIMATIQ_API_KEY="]
    ignored = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignored
