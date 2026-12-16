"""Step 1, data prep: M5 sales in, clean and validated daily sales out.

Loads a small, seeded sample of store-item series from the M5 Walmart dataset, fills
missing days with zero sales, checks the result (expected columns, no negative sales,
no gaps in the calendar) and writes Parquet. Everything downstream trusts this output,
so validation lives here, and the Dagster asset checks call the same validation code.
"""
