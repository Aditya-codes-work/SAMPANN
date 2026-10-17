"""The models we compare: two simple baselines, LightGBM, XGBoost, Random Forest and Ridge.

All of them have fit(df, y) and predict(df) on the feature tables from features.py. Settings
are reasonable defaults, not tuned. Tuning would need its own validation months so the test
months stay unseen.
"""
import numpy as np
import pandas as pd


class MeanBaseline:
    """Average target by the first key group with enough rows, falling back to wider groups.

    demand:    (dish, meal, weekday) -> (dish, meal) -> (category, meal) -> all
    headcount: (meal, weekday, special_day) -> (meal, weekday) -> meal -> all
    """

    def __init__(self, levels, min_rows=2):
        self.levels = levels
        self.min_rows = min_rows

    def fit(self, df, y):
        d = df.assign(_y=np.asarray(y, float))
        self.tables = []
        for keys in self.levels:
            g = d.groupby(keys)["_y"].agg(["mean", "count"])
            self.tables.append((keys, g[g["count"] >= self.min_rows]["mean"]))
        self.overall = float(d["_y"].mean())
        return self

    def predict(self, df):
        pred = pd.Series(np.nan, index=df.index)
        for keys, table in self.tables:
            miss = pred.isna()
            if not miss.any():
                break
            idx = pd.MultiIndex.from_frame(df.loc[miss, keys]) if len(keys) > 1 else df.loc[miss, keys[0]]
            pred[miss] = table.reindex(idx).values
        return pred.fillna(self.overall).values


class RecentBaseline:
    """Uses one 'recent' feature directly (last week's headcount, or the dish's last 3 servings)."""

    def __init__(self, col, fallback):
        self.col = col
        self.fallback = fallback

    def fit(self, df, y):
        self.fallback.fit(df, y)
        return self

    def predict(self, df):
        base = self.fallback.predict(df)
        return np.where(df[self.col].notna(), df[self.col], base)


class TabularModel:
    """Wraps the ML models so they all take the same feature table."""

    def __init__(self, name, cats, nums, seed=42, quantile=None):
        self.name = name
        self.cats = cats
        self.nums = nums
        self.seed = seed
        self.quantile = quantile

    def _make(self):
        if self.name == "lightgbm":
            import lightgbm as lgb
            extra = {"objective": "quantile", "alpha": self.quantile} if self.quantile else {}
            return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                     min_child_samples=10, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, random_state=self.seed, verbose=-1, **extra)
        if self.name == "xgboost":
            import xgboost as xgb
            return xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                    colsample_bytree=0.8, enable_categorical=True, tree_method="hist",
                                    random_state=self.seed)
        if self.name == "random_forest":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=self.seed, n_jobs=-1)
        if self.name == "ridge":
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
            prep = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.cats),
                ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), self.nums),
            ])
            return make_pipeline(prep, Ridge(alpha=1.0))
        raise ValueError(f"unknown model {self.name}")

    def _table(self, df):
        X = df[self.cats + self.nums].copy()
        for c in self.nums:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        if self.name == "ridge":
            for c in self.cats:
                X[c] = X[c].astype(str)
            return X
        for c in self.cats:
            v = X[c].astype(str)
            v = v.where(v.isin(self.levels[c]))   # a dish never seen in training becomes missing
            X[c] = pd.Categorical(v, categories=self.levels[c])
            if self.name == "random_forest":
                X[c] = X[c].cat.codes.replace(-1, np.nan).astype(float)
        return X

    def fit(self, df, y):
        self.levels = {c: sorted(df[c].astype(str).unique()) for c in self.cats}
        self.model = self._make()
        self.model.fit(self._table(df), np.asarray(y, float))
        return self

    def predict(self, df):
        return self.model.predict(self._table(df))

    def shap_values(self, df):
        """Per-row feature contributions (TreeSHAP), only for LightGBM."""
        if self.name != "lightgbm":
            raise ValueError("SHAP values are only set up for the LightGBM model")
        X = self._table(df)
        contrib = self.model.predict(X, pred_contrib=True)
        return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=df.index), contrib[:, -1]


class EmpiricalQuantile:
    """Quantile of the past values for the same dish and meal (falls back to category and meal)."""

    def __init__(self, q, min_rows=4):
        self.q = q
        self.min_rows = min_rows

    def fit(self, df, y):
        d = df.assign(_y=np.asarray(y, float))
        self.levels = []
        for keys in (["dish", "meal"], ["category", "meal"], ["meal"]):
            g = d.groupby(keys)["_y"].agg(lambda s: s.quantile(self.q) if len(s) >= self.min_rows else np.nan)
            self.levels.append((keys, g.dropna()))
        self.overall = float(d["_y"].quantile(self.q))
        return self

    def predict(self, df):
        pred = pd.Series(np.nan, index=df.index)
        for keys, table in self.levels:
            miss = pred.isna()
            idx = pd.MultiIndex.from_frame(df.loc[miss, keys]) if len(keys) > 1 else df.loc[miss, keys[0]]
            pred[miss] = table.reindex(idx).values
        return pred.fillna(self.overall).values


DEMAND_LEVELS = [["dish", "meal", "weekday"], ["dish", "meal"], ["category", "meal"], ["meal"]]
HEAD_LEVELS = [["meal", "weekday", "special_day"], ["meal", "weekday"], ["meal"]]


def make(name, kind, cats, nums, seed=42, quantile=None):
    """kind is 'demand' or 'headcount'."""
    levels = DEMAND_LEVELS if kind == "demand" else HEAD_LEVELS
    if name == "baseline_mean":
        return MeanBaseline(levels)
    if name == "baseline_recent":
        col = "pop_last" if kind == "demand" else "lag7"
        return RecentBaseline(col, MeanBaseline(levels))
    if name == "empirical_quantile":
        return EmpiricalQuantile(quantile)
    return TabularModel(name, cats, nums, seed=seed, quantile=quantile)
