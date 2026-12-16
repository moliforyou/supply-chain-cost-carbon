import pandas as pd
import pyarrow as pa
import pytest

from costcarbon.storage import write_parquet


def sales(value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": ["FOODS_1_001_CA_1", "FOODS_1_001_CA_1"],
            "ds": pd.date_range("2016-01-01", periods=2, freq="D"),
            "y": [value, value],
        }
    )


def test_round_trips_types_and_leaves_only_the_target(tmp_path):
    target = tmp_path / "nested" / "dir" / "sales.parquet"
    write_parquet(sales(1.0), target)

    # assert_frame_equal checks dtypes too: dates come back as dates, floats as floats.
    pd.testing.assert_frame_equal(pd.read_parquet(target), sales(1.0))
    assert list(target.parent.iterdir()) == [target]


def test_artifact_gets_the_same_permissions_as_any_new_file(tmp_path):
    target = tmp_path / "sales.parquet"
    ordinary = tmp_path / "ordinary"
    ordinary.write_bytes(b"")
    write_parquet(sales(1.0), target)

    assert target.stat().st_mode == ordinary.stat().st_mode


def test_rerun_replaces_the_file(tmp_path):
    target = tmp_path / "sales.parquet"
    write_parquet(sales(1.0), target)
    write_parquet(sales(2.0), target)

    pd.testing.assert_frame_equal(pd.read_parquet(target), sales(2.0))
    assert list(tmp_path.iterdir()) == [target]


def test_failed_write_keeps_the_previous_file_and_no_temp_file(tmp_path):
    target = tmp_path / "sales.parquet"
    write_parquet(sales(1.0), target)

    # Parquet needs one type per column, so a column mixing str and int cannot be written.
    unwritable = sales(2.0).assign(unique_id=["FOODS_1_001_CA_1", 1])
    with pytest.raises(pa.ArrowException):
        write_parquet(unwritable, target)

    pd.testing.assert_frame_equal(pd.read_parquet(target), sales(1.0))
    assert list(tmp_path.iterdir()) == [target]
