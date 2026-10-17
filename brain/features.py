"""Feature tables for the headcount and demand models.

Every "recent" feature only uses dates strictly before the row's date, so a model never sees
the day it is predicting. tests/test_features.py checks this.
"""
import numpy as np
import pandas as pd

DEMAND_CATS = ["dish", "category", "meal", "weekday", "special_day"]
DEMAND_NUMS = ["n_dishes", "n_same_category", "pop_last", "pop_any", "days_since", "n_prev",
               "cat_pop_last", "partner_pop", "ran_out_prev"]
HEAD_CATS = ["meal", "weekday", "special_day"]
HEAD_NUMS = ["lag7", "last", "roll7", "roll28"]


def prior_rolling(daily, keys, col, window):
    """Mean of the previous `window` values of col for each key group (not counting this row)."""
    daily = daily.sort_values(keys + ["date"])
    return (daily.groupby(keys)[col]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean()))


def prior_days(daily, keys, col, days):
    """Mean of col over the `days` days before each date (the date itself not included)."""
    out = pd.Series(np.nan, index=daily.index)
    for _, g in daily.groupby(keys):
        s = g.set_index("ts")[col].sort_index()
        r = s.rolling(f"{days}D", closed="left").mean()
        out.loc[g.sort_values("ts").index] = r.values
    return out


def demand_features(prod, window=3):
    """prod: cleaned production rows. Rows for future dates can be included with no target."""
    df = prod.copy()
    df["ts"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "meal", "dish"]).reset_index(drop=True)
    if "usable" not in df.columns:
        df["usable"] = df["served_per_head"].notna()
    target = df["served_per_head"].where(df["usable"].astype(bool))

    # co-served dishes in the same meal
    df["n_dishes"] = df.groupby(["date", "meal"])["dish"].transform("count")
    df["n_same_category"] = df.groupby(["date", "meal", "category"])["dish"].transform("count") - 1

    # recent popularity of this dish at this meal
    hist = df.assign(y=target)
    one = hist[["dish", "meal", "date", "y"]].dropna()
    one = one.assign(pop_last=prior_rolling(one, ["dish", "meal"], "y", window))
    df = df.merge(one[["dish", "meal", "date", "pop_last"]], on=["dish", "meal", "date"], how="left")
    # if today's target is missing, take the last known value instead
    df["pop_last"] = fill_from_past(df, ["dish", "meal"], "pop_last", one, window)

    # same dish at any meal, one value per date
    any_meal = hist.groupby(["dish", "date"], as_index=False)["y"].mean().dropna()
    any_meal["pop_any"] = prior_rolling(any_meal, ["dish"], "y", window)
    df = df.merge(any_meal[["dish", "date", "pop_any"]], on=["dish", "date"], how="left")

    # days since the dish was last served and how often it has been served
    seen = df[["dish", "date"]].drop_duplicates().sort_values(["dish", "date"])
    seen["ts"] = pd.to_datetime(seen["date"])
    seen["days_since"] = seen.groupby("dish")["ts"].diff().dt.days
    seen["n_prev"] = seen.groupby("dish").cumcount()
    df = df.merge(seen[["dish", "date", "days_since", "n_prev"]], on=["dish", "date"], how="left")

    # category level popularity over the last 14 days at this meal
    cat_daily = hist.groupby(["category", "meal", "date"], as_index=False)["y"].mean()
    cat_daily["ts"] = pd.to_datetime(cat_daily["date"])
    cat_daily["cat_pop_last"] = prior_days(cat_daily, ["category", "meal"], "y", 14)
    df = df.merge(cat_daily[["category", "meal", "date", "cat_pop_last"]],
                  on=["category", "meal", "date"], how="left")

    # how popular the other main dishes in the meal are, relative to their category
    df["rel_pop"] = df["pop_last"] / df["cat_pop_last"]
    sums = df.groupby(["date", "meal"])["rel_pop"].transform("sum")
    counts = df.groupby(["date", "meal"])["rel_pop"].transform("count")
    own = df["rel_pop"].fillna(0)
    others = counts - df["rel_pop"].notna().astype(int)
    df["partner_pop"] = (sums - own) / others.where(others > 0)

    # how often this dish ran out recently (then served kg is less than demand)
    ro = hist[["dish", "meal", "date"]].assign(r=hist["ran_out"].astype(float).where(hist["cooked_kg"].notna()))
    ro = ro.dropna()
    ro["ran_out_prev"] = prior_rolling(ro, ["dish", "meal"], "r", window)
    df = df.merge(ro[["dish", "meal", "date", "ran_out_prev"]], on=["dish", "meal", "date"], how="left")

    df["target"] = target
    return df.drop(columns=["rel_pop"])


def fill_from_past(df, keys, col, known, window):
    """For rows with no target of their own (future days), pop_last = mean of the last values."""
    out = df[col].copy()
    miss = out.isna()
    if not miss.any():
        return out
    known = known.sort_values("date")
    for i in df.index[miss]:
        r = df.loc[i]
        past = known[(known["dish"] == r["dish"]) & (known["meal"] == r["meal"]) & (known["date"] < r["date"])]
        if len(past):
            out.at[i] = past["y"].tail(window).mean()
    return out


def headcount_features(meals, col="headcount"):
    """meals: cleaned meals rows. Future dates can be included with headcount blank.

    col is the per-meal number to forecast. waste_model.py uses the same features for
    plate waste kg and leftover kg.
    """
    df = meals.copy()
    df["ts"] = pd.to_datetime(df["date"])
    df = df.sort_values(["meal", "ts"]).reset_index(drop=True)
    by_key = df.set_index(["meal", "ts"])[col]
    week_ago = list(zip(df["meal"], df["ts"] - pd.Timedelta(days=7)))
    df["lag7"] = [by_key.get(k, np.nan) for k in week_ago]
    df["last"] = np.nan
    df["roll7"] = np.nan
    df["roll28"] = np.nan
    for meal, g in df.groupby("meal"):
        s = g.set_index("ts")[col]
        df.loc[g.index, "roll7"] = s.rolling("7D", closed="left").mean().values
        df.loc[g.index, "roll28"] = s.rolling("28D", closed="left").mean().values
        df.loc[g.index, "last"] = s.ffill().shift(1).values
    df["target"] = df[col]
    return df.sort_values(["date", "meal"]).reset_index(drop=True)
