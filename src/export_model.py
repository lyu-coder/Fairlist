"""Train the web version of the FairList model with explicit one-hot columns, and export the trees to JSON.
The 3 demo homes are held out so the live demo shows honest out-of-sample predictions."""
import json, numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

df = pd.read_csv("../data/data_clean.csv", dtype={"ZIP": str})
DEMO = ["97 Elmwood Street U:207", "35 Acton St", "202 Totten Pond Road"]
NUM = ["SQUARE_FEET", "NO_BEDROOMS", "FULL_BATHS", "HALF_BATHS", "HOME_AGE", "PARKING", "LAUNDRY_IN_UNIT", "MONTHS_SINCE_2024"]
CITIES = sorted(df.CITY.unique()); TYPES = ["CC", "MF", "SF"]
zc = df.ZIP.value_counts(); ZIPS = sorted(zc[zc >= 5].index)

def encode(d):
    X = d[NUM].astype(float).copy()
    for c in CITIES: X[f"CITY_{c}"] = (d.CITY == c).astype(float)
    for t in TYPES: X[f"TYPE_{t}"] = (d.PROP_TYPE == t).astype(float)
    for z in ZIPS: X[f"ZIP_{z}"] = (d.ZIP == z).astype(float)
    X["ZIP_other"] = (~d.ZIP.isin(ZIPS)).astype(float)
    return X

params = dict(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
              colsample_bytree=0.8, random_state=42, n_jobs=4)
X, y = encode(df), np.log(df.SALE_PRICE)
p = np.exp(cross_val_predict(XGBRegressor(**params), X, y, cv=KFold(5, shuffle=True, random_state=42)))
print("CV R2 (web encoding):", round(r2_score(df.SALE_PRICE, p), 3),
      "median % err:", round(float(np.median(abs(p - df.SALE_PRICE) / df.SALE_PRICE)) * 100, 1))

train = df[~df.ADDRESS.isin(DEMO)]
m = XGBRegressor(**params).fit(encode(train), np.log(train.SALE_PRICE))
booster = m.get_booster()
trees = [json.loads(t) for t in booster.get_dump(dump_format="json", with_stats=False)]
base = float(json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))

def compact(n):  # [feature, threshold, yes, no, missing] or leaf value
    if "leaf" in n: return round(n["leaf"], 6)
    kids = {c["nodeid"]: compact(c) for c in n["children"]}
    return [n["split"], n["split_condition"], kids[n["yes"]], kids[n["no"]], n["missing"] == n["yes"]]

# reference numbers the page uses for explanations and defaults
city_info = {}
for c in CITIES:
    s = df[df.CITY == c]
    city_info[c] = {"zips": sorted(s.ZIP.unique()), "ppsf": round(s.SOLD_PRICE_PER_SQFT.median()),
                    "median": {"SQUARE_FEET": int(s.SQUARE_FEET.median()), "NO_BEDROOMS": int(s.NO_BEDROOMS.median()),
                               "FULL_BATHS": int(s.FULL_BATHS.median()), "HALF_BATHS": int(s.HALF_BATHS.median()),
                               "HOME_AGE": int(s.HOME_AGE.median()), "PARKING": int(s.PARKING.median())}}
demo = []
for a in DEMO:
    r = df[df.ADDRESS == a].iloc[0]
    demo.append({"address": a.replace(" U:", " #").title().replace("#207", "#207"), "city": r.CITY, "zip": r.ZIP,
                 "type": r.PROP_TYPE, "sqft": int(r.SQUARE_FEET), "beds": int(r.NO_BEDROOMS),
                 "full": int(r.FULL_BATHS), "half": int(r.HALF_BATHS), "year": int(r.YEAR_BUILT),
                 "parking": int(r.PARKING), "laundry": int(r.LAUNDRY_IN_UNIT), "list": int(r.LIST_PRICE),
                 "month": int(r.MONTHS_SINCE_2024), "sale": int(r.SALE_PRICE), "days": int(r.MARKET_TIME)})

model = {"base": base, "trees": [compact(t) for t in trees], "num": NUM, "cities": CITIES, "types": TYPES,
         "zips": ZIPS, "city_info": city_info, "demo": demo, "n_train": len(df),
         "cv_r2": round(r2_score(df.SALE_PRICE, p), 2)}
json.dump(model, open("../web/model.json", "w"), separators=(",", ":"))

# python reference predictions for JS verification
ref = df[df.ADDRESS.isin(DEMO)].copy()
ref["PY_PRED"] = np.exp(m.predict(encode(ref)))
ref[["ADDRESS", "LIST_PRICE", "SALE_PRICE", "PY_PRED"]].to_csv("../results/ref_preds.csv", index=False)
print(ref[["ADDRESS", "LIST_PRICE", "SALE_PRICE", "PY_PRED"]].round(0).to_string())
print("base_score", base, "trees", len(trees))

# ---- address lookup table: every home with its out-of-fold (never-seen) fair value ----
h = df.assign(OOF=p)
def tidy(a):
    a = " ".join(str(a).split()).replace(" U:", " #").replace(" Unit:", " #")
    return a.title() if a.isupper() or a.islower() else a
homes = [[tidy(r.ADDRESS), r.CITY, r.ZIP, r.PROP_TYPE, int(r.SQUARE_FEET), int(r.NO_BEDROOMS), int(r.FULL_BATHS),
          int(r.HALF_BATHS), int(r.YEAR_BUILT), int(r.PARKING), int(r.LAUNDRY_IN_UNIT), int(r.LIST_PRICE),
          int(r.SALE_PRICE), int(r.MARKET_TIME), int(round(r.OOF, -3)), r.SETTLED_DATE] for r in h.itertuples()]
json.dump({"cols": ["address","city","zip","type","sqft","beds","full","half","year","parking","laundry",
                    "list","sale","days","oof","settled"], "rows": homes}, open("../web/homes.json", "w"), separators=(",", ":"))
print("homes", len(homes))
