# Seed demand analysis and forecasting

Which seed products deserve inventory review, and how far can monthly sales history take a forecast? I cleaned **307,831 SKU-month records across 7,006 products**, then studied the **2,102 highest-volume SKUs**. The [original preparation code](prepare_sales.py) aligns sales with stockout logs, estimates demand in flagged months, and removes prelaunch gaps. I used STL to extract seasonal patterns, ranked products by total sales, recent sales and trend, and clustered similar demand histories with K-means.

In the original three-SKU pilot, Prophet had lower six-month MAE on a seasonal example (61 vs. 66 units), while Holt-Winters did better on a steadier example (133 vs. 168 units). The pilot used full-history demand profiles to configure the models, so its errors are exploratory.

## Run the public example

The [Python analysis](analysis.py) generates 72 months of **synthetic** sales for 60 fictional SKUs. It holds out the last six months before selecting products or fitting clusters. For one representative of each cluster, it compares both forecasts against the same observed months. From the repository root in a Python 3.12 environment:

```sh
python -m pip install -r requirements.txt
python analysis.py
```

[Sample forecast errors](results/sample-forecast-errors.csv) · [Sample SKU priorities](results/sample-priorities.csv)

![Six-month forecast comparisons for three fictional seed products](results/sample-forecasts.png)
