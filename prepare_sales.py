"""Rebuild the original descriptive study's monthly panel from its two input tables."""

import argparse

import pandas as pd
from sklearn.impute import KNNImputer


def prepare_sales(wide, stockouts):
    """Reproduce the study window and retain a flag for stockout-imputed months."""
    keys = ["ProdSku", "months"]
    identifiers = ["ProdSku", "Kind", "Size", "BurnRate"]
    sales = wide.drop(columns=["ParentSku", "FirstSaleDate"]).melt(
        id_vars=identifiers, var_name="months", value_name="sales"
    )
    sales["months"] = pd.to_datetime(sales["months"], format="%m/%d/%Y")
    sales = sales.loc[sales["months"] >= "2021-01-01"].drop_duplicates(keys + ["sales"])
    stockouts = stockouts.rename(columns={"prod_sku": "ProdSku", "date_record": "months"})
    stockouts["months"] = pd.to_datetime(stockouts["months"])
    flags = stockouts.assign(stockout=stockouts["total_stockout"] > 0).groupby(keys)["stockout"].any()
    sales = sales.merge(flags, on=keys, how="left", validate="one_to_one")
    sales["stockout"] = sales["stockout"].eq(True)

    # The original eligibility check used Jan 2021 through Jan 2024 (37 months).
    reference = sales.loc[sales["months"] <= "2024-01-01"]
    coverage = reference.groupby("ProdSku")["sales"].count() / 37
    sales = sales.loc[sales["ProdSku"].isin(coverage[coverage >= 0.4].index)].copy()
    sales.loc[sales["stockout"], "sales"] = float("nan")
    panel = sales.pivot(index="months", columns="ProdSku", values="sales")
    observed = panel.dropna(axis="columns", how="all")
    imputed = pd.DataFrame(
        KNNImputer(n_neighbors=2, weights="distance").fit_transform(observed),
        index=observed.index, columns=observed.columns
    )
    flags = sales["stockout"]
    lookup = pd.MultiIndex.from_frame(sales.loc[flags, ["months", "ProdSku"]])
    sales.loc[flags, "sales"] = imputed.stack().reindex(lookup).to_numpy()

    groups = sales.groupby("ProdSku")["sales"]
    eligible = (groups.transform("size") - groups.transform("count") < 12)
    eligible &= sales["sales"].gt(0).groupby(sales["ProdSku"]).transform("sum") >= 6
    sales = sales.loc[eligible].sort_values(keys)
    started = sales["sales"].notna().groupby(sales["ProdSku"]).cummax()
    return sales.loc[started].reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sales_csv", help="Wide SKU sales with monthly columns")
    parser.add_argument("stockouts_csv", help="Monthly stockout counts")
    args = parser.parse_args()
    panel = prepare_sales(pd.read_csv(args.sales_csv), pd.read_csv(args.stockouts_csv))
    print(f"{len(panel):,} SKU-month records across {panel['ProdSku'].nunique():,} SKUs")
