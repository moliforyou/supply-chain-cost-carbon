"""Step 2, demand forecasting: clean daily sales in, 28-day forecast per store-item out.

Most store-item series in M5 sell zero units on most days (intermittent demand). This
package backtests intermittent-demand models against a naive baseline, keeps the best
model per series by MAE, and saves the fitted models so the API can forecast without
retraining.
"""
