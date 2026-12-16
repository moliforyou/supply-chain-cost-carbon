"""Run data prep from the shell: `uv run python -m costcarbon.data`.

Where it sits: the entry point for step 1 until the Dagster stage wraps the same
functions in assets. In: `Settings` (seed, sample size, data dir). Out: the raw subset
and clean sales as Parquet under the data dir, and a short summary on stdout.

The raw subset is saved before cleaning so the gaps cleaning fills can be inspected,
and cleaning can be rerun without touching M5 again. Clean sales are saved only after
they pass validation, so a bad run never replaces the last good file.
"""

from costcarbon.config import get_settings
from costcarbon.data.clean import clean_sales
from costcarbon.data.m5 import load_raw_sales
from costcarbon.data.validate import DataValidationError, validate_sales
from costcarbon.storage import write_parquet


def main() -> None:
    settings = get_settings()
    paths = settings.paths

    raw = load_raw_sales(settings)
    write_parquet(raw, paths.raw_sales)

    clean = clean_sales(raw)
    failures = validate_sales(clean)
    if failures:
        raise DataValidationError(failures)
    write_parquet(clean, paths.clean_sales)

    first, last = clean["ds"].min().date(), clean["ds"].max().date()
    print(
        f"series:          {clean['unique_id'].nunique()} "
        f"({clean['item_id'].nunique()} items in {clean['cat_id'].nunique()} categories, "
        f"{clean['store_id'].nunique()} stores)\n"
        f"rows:            {len(clean):,} ({len(clean) - len(raw):,} missing days filled with 0)\n"
        f"date range:      {first} to {last} ({clean['ds'].nunique()} days)\n"
        f"zero-sales days: {(clean['y'] == 0).mean():.1%}\n"
        f"raw subset:      {paths.raw_sales}\n"
        f"clean sales:     {paths.clean_sales}"
    )


if __name__ == "__main__":
    main()
