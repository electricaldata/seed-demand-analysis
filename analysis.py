"""Rank seed SKUs and compare six-month forecasts on a reproducible sample."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL


HORIZON = 6
PERIOD = 12


def sample_sales():
    """Simulate three demand patterns with varying volume and launch dates."""
    rng = np.random.default_rng(42)
    months = pd.date_range("2020-01-01", periods=72, freq="MS")
    t = np.arange(len(months))
    rows = {}
    for i in range(60):
        volume = rng.uniform(35, 110)
        seasonal = np.sin(2 * np.pi * (t - 2) / PERIOD)
        shapes = (1.4 + 0.75 * seasonal, 1 + 0.009 * t,
                  1 + 1.6 * np.exp(-t / 9) + 0.25 * seasonal)
        units = rng.poisson(volume * shapes[i % 3]).astype(float)
        units[:rng.integers(0, 7)] = np.nan
        rows[f"DEMO-{i + 1:02d}"] = units
    return pd.DataFrame(rows, index=months).rename_axis("month")


def segment(history):
    """Select the top 30% by volume and rank and cluster their training histories."""
    volume = history.sum()
    selected = volume.nlargest(int(np.ceil(len(volume) * 0.30))).index
    features = []
    for sku in selected:
        values = history[sku].dropna()
        trend = STL(values, period=PERIOD, robust=True).fit().trend
        slope = np.polyfit(np.arange(len(trend)), trend, 1)[0]
        features.append((sku, volume[sku], values.tail(6).mean(), slope))

    ranks = pd.DataFrame(features, columns=["sku", "total", "recent_mean", "trend"]).set_index("sku")
    scaled = MinMaxScaler().fit_transform(ranks)
    ranks["priority"] = scaled @ np.array([0.4, 0.3, 0.5])
    shapes = history[selected].T
    center = shapes.sub(shapes.mean(axis=1), axis=0)
    shapes = center.div(shapes.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0)
    model = KMeans(n_clusters=3, n_init=10, random_state=42).fit(shapes)
    ranks["cluster"] = model.labels_
    distances = model.transform(shapes)
    ranks["distance_to_center"] = distances[np.arange(len(shapes)), model.labels_]
    ranks = ranks.sort_values("priority", ascending=False)
    fraction = np.arange(len(ranks)) / len(ranks)
    ranks["abc_class"] = np.select([fraction < 0.2, fraction < 0.5], ["A", "B"], default="C")
    return ranks


def forecast(training, dates):
    """Fit on known months and forecast only the six evaluation dates."""
    ets = ExponentialSmoothing(training, trend="add", seasonal="add", seasonal_periods=PERIOD).fit()
    prophet = Prophet(yearly_seasonality=3, weekly_seasonality=False, daily_seasonality=False,
                      uncertainty_samples=0)
    frame = training.rename("y").rename_axis("ds").reset_index()
    prophet.fit(frame)
    predicted = prophet.predict(pd.DataFrame({"ds": dates}))["yhat"]
    return {"Holt-Winters": np.asarray(ets.forecast(len(dates))), "Prophet": predicted.to_numpy()}


def main():
    sales = sample_sales()
    training, test = sales.iloc[:-HORIZON], sales.iloc[-HORIZON:]
    ranks = segment(training)
    examples = ranks.groupby("cluster")["distance_to_center"].idxmin()
    results = Path("results")
    results.mkdir(exist_ok=True)
    ranks.round(4).to_csv(results / "sample-priorities.csv")
    scores = []
    fig, axes = plt.subplots(len(examples), 1, figsize=(8, 6.8), sharex=True, layout="constrained")
    for ax, sku in zip(axes, examples):
        history = training[sku].dropna()
        actual = test[sku]
        ax.plot(history.tail(24), color="#82939c", label="Training history")
        ax.plot(actual, marker="o", color="#203145", label="Held-out sales")
        for (name, values), color in zip(forecast(history, actual.index).items(), ["#ba582b", "#19786f"]):
            errors = actual.to_numpy() - values
            scores.append((sku, name, np.abs(errors).mean(), np.sqrt(np.mean(errors ** 2))))
            ax.plot(actual.index, values, color=color, linestyle="--", label=name)
        ax.axvline(actual.index[0], color="#b9b9b9", lw=0.8)
        ax.set_title(sku, loc="left", fontsize=10)
        ax.set_ylabel("Units")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncols=2, fontsize=8)
    fig.suptitle("Six-month forecasts on simulated seed sales")
    fig.savefig(results / "sample-forecasts.png", dpi=135)
    plt.close(fig)
    metrics = pd.DataFrame(scores, columns=["sku", "model", "MAE", "RMSE"]).round(2)
    metrics.to_csv(results / "sample-forecast-errors.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
