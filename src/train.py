"""FairList: clean MLS data for 5 Greater Boston cities and train a price model."""
import json, numpy as np, pandas as pd, joblib
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

raw = pd.read_csv("../data/data_raw.csv")
log = {"raw_rows": len(raw)}
df = raw.copy()

# ---------- Cleaning ----------
df["CITY"] = df.TOWN_DESC.str.split(",").str[0].str.strip()
df["ZIP"] = df.ZIP_CODE.astype(str).str.zfill(5)          # restore leading zero
df["FULL_BATHS"] = df.BTH_DESC.str.extract(r"(\d+)f").astype(float)
df["HALF_BATHS"] = df.BTH_DESC.str.extract(r"(\d+)h").astype(float)
df["PARKING"] = df.TOTAL_PARKING_CC + df.TOTAL_PARKING_SF + df.TOTAL_PARKING_MF
df["LAUNDRY_IN_UNIT"] = df.LAUNDRY_FEATURES_CC.fillna("").str.contains("In Unit").astype(int)
df["SETTLED"] = pd.to_datetime(df.SETTLED_DATE, format="%m/%d/%Y")
df["MONTHS_SINCE_2024"] = (df.SETTLED.dt.year - 2024) * 12 + df.SETTLED.dt.month
df["HOME_AGE"] = 2025 - df.YEAR_BUILT

mask_bad = (
    (df.YEAR_BUILT > 2026) | (df.SQUARE_FEET < 300)        # sentinel year 9999, impossible sizes
    | (df.NO_BEDROOMS > 12)                                  # data-entry outliers
)
log["removed_bad_values"] = int(mask_bad.sum()); df = df[~mask_bad]
lo, hi = df.SOLD_PRICE_PER_SQFT.quantile([0.01, 0.99])
mask_out = (df.SOLD_PRICE_PER_SQFT < lo) | (df.SOLD_PRICE_PER_SQFT > hi)
log["removed_price_outliers"] = int(mask_out.sum()); df = df[~mask_out].copy()
log["clean_rows"] = len(df)

NUM = ["SQUARE_FEET", "NO_BEDROOMS", "FULL_BATHS", "HALF_BATHS", "HOME_AGE",
       "PARKING", "LAUNDRY_IN_UNIT", "MONTHS_SINCE_2024"]
CAT = ["CITY", "PROP_TYPE", "ZIP"]
keep = ["ADDRESS", "ZIP", "CITY", "TOWN_DESC", "PROP_TYPE", "LIST_PRICE", "SALE_PRICE",
        "SOLD_PRICE_PER_SQFT", "MARKET_TIME", "YEAR_BUILT", "SETTLED_DATE"] + NUM
df[list(dict.fromkeys(keep))].to_csv("../data/data_clean.csv", index=False)

X, y = df[NUM + CAT], np.log(df.SALE_PRICE)   # model log price -> errors in %

def pipe(model, scale=False):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT)],
                            remainder="passthrough")
    return Pipeline([("pre", pre), ("m", model)])

models = {
    "Linear (Ridge)": pipe(RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "Random Forest": pipe(RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    "XGBoost": pipe(XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, random_state=42, n_jobs=4)),
}
kf = KFold(5, shuffle=True, random_state=42)
results, oof = {}, {}
for name, m in models.items():
    p = cross_val_predict(m, X, y, cv=kf)
    oof[name] = np.exp(p)
    ape = np.abs(np.exp(p) - df.SALE_PRICE) / df.SALE_PRICE
    results[name] = {"R2_price": round(r2_score(df.SALE_PRICE, np.exp(p)), 3),
                     "R2_log": round(r2_score(y, p), 3),
                     "MAE_$": int(mean_absolute_error(df.SALE_PRICE, np.exp(p))),
                     "median_abs_pct_err": round(float(np.median(ape)) * 100, 1),
                     "within_10pct": round(float((ape <= .10).mean()) * 100, 1)}
    print(name, results[name])

best = max(results, key=lambda k: results[k]["R2_price"])
print("BEST:", best)
final = models[best].fit(X, y)
joblib.dump({"model": final, "num": NUM, "cat": CAT}, "../results/fairlist_model.joblib")

# out-of-fold predictions -> fair value vs list price (for the demo)
df["PRED_PRICE"] = oof[best].round(-3)
df["LIST_VS_FAIR_PCT"] = ((df.LIST_PRICE - df.PRED_PRICE) / df.PRED_PRICE * 100).round(1)
df["VERDICT"] = pd.cut(df.LIST_VS_FAIR_PCT, [-np.inf, -7, 7, np.inf],
                       labels=["Underpriced", "Fair", "Overpriced"])
df.to_csv("../data/predictions.csv", index=False)
json.dump({"cleaning": log, "results": results, "best": best}, open("../results/metrics.json", "w"), indent=2)
print(log)
