"""Step 2, demand forecasting: clean daily sales in, 28-day forecast per store-item out.

Most store-item series in M5 sell zero units on most days (intermittent demand). This
package backtests four intermittent-demand models and a naive baseline on the last 28
days, keeps the intermittent model with the lowest MAE per series, refits it on the full
history, and saves the fitted models so the API can forecast without retraining.

    models.py      the candidates and the baseline, by name
    backtest.py    holdout MAE per series and model, and the selection rule
    forecaster.py  the refit models: predict one series or all, save and load
"""
