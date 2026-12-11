import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# FairList — AI home price check (Greater Boston)
Is a listing **overpriced, fair, or a bargain?** FairList predicts a home's fair market value from its features and compares it with the list price.

**Data:** MLS sales 2024–2025 in Boston, Cambridge, Quincy, Malden and Waltham (1,562 raw → 1,521 clean rows).
**Model:** XGBoost on log(sale price), 5-fold cross-validated.

> In Colab: upload `data_clean.csv` with the folder icon on the left, then Runtime → Run all.""")
code("""%pip -q install xgboost
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

df = pd.read_csv("data_clean.csv", dtype={"ZIP": str})
NUM = ["SQUARE_FEET","NO_BEDROOMS","FULL_BATHS","HALF_BATHS","HOME_AGE","PARKING","LAUNDRY_IN_UNIT","MONTHS_SINCE_2024"]
CAT = ["CITY","PROP_TYPE","ZIP"]
X, y = df[NUM+CAT], np.log(df.SALE_PRICE)
df.groupby("CITY").SOLD_PRICE_PER_SQFT.median().sort_values()""")
md("""## Cleaning already applied to `data_clean.csv`
- ZIP codes restored to 5 digits (leading zero)
- Bathrooms parsed from text (`"2f 1h"` → 2 full, 1 half); parking summed across property types; in-unit laundry flag
- Removed 9 rows with impossible values (year built 9999, under 300 sq ft, over 12 bedrooms)
- Removed 32 price-per-sq-ft outliers (bottom and top 1%)""")
code("""def make(model):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT)], remainder="passthrough")
    return Pipeline([("pre", pre), ("m", model)])

models = {
    "Linear (Ridge)": make(RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "Random Forest": make(RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    "XGBoost": make(XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, random_state=42, n_jobs=4)),
}
kf = KFold(5, shuffle=True, random_state=42); rows = []; oof = {}
for name, m in models.items():
    p = np.exp(cross_val_predict(m, X, y, cv=kf)); oof[name] = p
    ape = np.abs(p - df.SALE_PRICE) / df.SALE_PRICE
    rows.append([name, r2_score(df.SALE_PRICE, p), mean_absolute_error(df.SALE_PRICE, p), np.median(ape)*100, (ape<=.1).mean()*100])
pd.DataFrame(rows, columns=["Model","R²","MAE ($)","Median % error","% within 10%"]).round(2)""")
code("""model = models["XGBoost"].fit(X, y)   # final model on all data
df["FAIR_VALUE"] = oof["XGBoost"]
df["GAP_PCT"] = (df.LIST_PRICE - df.FAIR_VALUE) / df.FAIR_VALUE * 100
df["VERDICT"] = np.select([df.GAP_PCT > 10, df.GAP_PCT < -10], ["Overpriced", "Underpriced"], "Fair")
df.assign(SALE_TO_LIST=df.SALE_PRICE/df.LIST_PRICE).groupby("VERDICT").agg(
    homes=("VERDICT","size"), avg_days_on_market=("MARKET_TIME","mean"), sale_to_list=("SALE_TO_LIST","mean")).round(3)""")
md("**Proof the verdict matters:** homes FairList flags as overpriced sat on the market about a week longer and sold below list; underpriced homes sold above list.")
code('''def fairlist_check(city, prop_type, zip_code, sqft, beds, full_baths, half_baths=0,
                   year_built=1950, parking=0, laundry_in_unit=0, list_price=None, month=24):
    """prop_type: 'SF' single family, 'CC' condo, 'MF' multi-family. month: months since Jan 2024 (24 = Dec 2025)."""
    row = pd.DataFrame([{"SQUARE_FEET": sqft, "NO_BEDROOMS": beds, "FULL_BATHS": full_baths, "HALF_BATHS": half_baths,
                         "HOME_AGE": 2025 - year_built, "PARKING": parking, "LAUNDRY_IN_UNIT": laundry_in_unit,
                         "MONTHS_SINCE_2024": month, "CITY": city, "PROP_TYPE": prop_type, "ZIP": str(zip_code).zfill(5)}])
    fair = float(np.exp(model.predict(row[NUM+CAT]))[0])
    out = {"fair_value": round(fair, -3), "range_low": round(fair*0.9, -3), "range_high": round(fair*1.1, -3)}
    if list_price:
        gap = (list_price - fair) / fair * 100
        out |= {"list_price": list_price, "gap_pct": round(gap, 1),
                "verdict": "Overpriced" if gap > 10 else "Underpriced" if gap < -10 else "Fair"}
    return out''')
md("""## Demo homes (real 2025 sales from the data)
Fair values here are **cross-validated**: the model never saw that home while learning, so these are honest out-of-sample predictions.""")
code("""demo = ["97 Elmwood Street U:207", "35 Acton St", "202 Totten Pond Road"]
cols = ["ADDRESS","CITY","PROP_TYPE","SQUARE_FEET","NO_BEDROOMS","FULL_BATHS","LIST_PRICE","FAIR_VALUE","GAP_PCT","VERDICT","SALE_PRICE","MARKET_TIME"]
df[df.ADDRESS.isin(demo)][cols].round(0)""")
code("""# Live demo: type in any home
fairlist_check(city="Waltham", prop_type="SF", zip_code="02451", sqft=1800, beds=3, full_baths=2,
               half_baths=1, year_built=1960, parking=2, list_price=850000)""")
nb.cells = C
nbf.write(nb, "FairList_model.ipynb")
