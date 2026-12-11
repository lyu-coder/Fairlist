import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, TXT, TXT2, BLUE, GRAY, ORANGE = "#191919", "#efefef", "#9c9c9c", "#338ced", "#5a5a5a", "#e76624"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": TXT,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.edgecolor": GRAY, "font.size": 15, "font.family": "DejaVu Sans"})

def clean(ax):
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)

M = json.load(open("../results/metrics.json"))
d = pd.read_csv("../data/predictions.csv")
# verdict band = +/-10%, matching the model's typical error (median 9.2%)
d["VERDICT"] = np.select([d.LIST_VS_FAIR_PCT > 10, d.LIST_VS_FAIR_PCT < -10],
                         ["Overpriced", "Underpriced"], "Fair")
d.to_csv("../data/predictions.csv", index=False)

# 1. model comparison
r = M["results"]; names = list(r); vals = [r[n]["R2_price"] for n in names]
fig, ax = plt.subplots(figsize=(10, 5.6))
b = ax.bar(names, vals, width=0.5, color=[GRAY, GRAY, BLUE])
for bar, v in zip(b, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=22, color=TXT, weight="bold")
ax.set_ylim(0, 1); ax.set_yticks([]); clean(ax)
ax.set_title("Accuracy (R²) of three models — higher is better", loc="left", color=TXT, fontsize=17, pad=14)
fig.tight_layout(); fig.savefig("../images/chart1_model_comparison.png", dpi=200); plt.close()

# 2. what drives price
imp = pd.read_csv("../results/importance.csv", index_col=0).iloc[:, 0]
label = {"SQUARE_FEET": "Square feet", "CITY": "City", "ZIP": "ZIP code / neighborhood",
         "FULL_BATHS": "Full bathrooms", "HOME_AGE": "Age of home", "PROP_TYPE": "Property type"}
top = imp.head(6)[::-1]; share = top / imp.clip(lower=0).sum() * 100
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.barh([label[i] for i in top.index], share, height=0.55, color=BLUE)
for y, v in enumerate(share): ax.text(v + 0.8, y, f"{v:.0f}%", va="center", fontsize=15, color=TXT)
ax.set_xticks([]); clean(ax); ax.spines["bottom"].set_visible(False)
ax.set_title("What drives the price (share of model importance)", loc="left", color=TXT, fontsize=17, pad=14)
fig.tight_layout(); fig.savefig("../images/chart2_price_drivers.png", dpi=200); plt.close()

# 3. predicted vs actual
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(d.SALE_PRICE / 1e6, d.PRED_PRICE / 1e6, s=14, color=BLUE, alpha=0.55, edgecolors="none")
lim = [0, 4.2]; ax.plot(lim, lim, color=TXT2, lw=1.5, ls="--")
ax.text(3.0, 3.25, "perfect prediction", color=TXT2, fontsize=12, rotation=40)
ax.set_xlim(lim); ax.set_ylim(lim); clean(ax); ax.spines["left"].set_visible(True)
ax.set_xlabel("Actual sale price ($M)"); ax.set_ylabel("FairList predicted price ($M)")
ax.set_title(f"Predicted vs. actual — {len(d):,} Greater Boston sales", loc="left", color=TXT, fontsize=16, pad=12)
fig.tight_layout(); fig.savefig("../images/chart3_pred_vs_actual.png", dpi=200); plt.close()

# 4. overpriced listings sit longer
order = ["Underpriced", "Fair", "Overpriced"]
days = d.groupby("VERDICT").MARKET_TIME.mean().reindex(order)
fig, ax = plt.subplots(figsize=(10, 5.6))
b = ax.bar(order, days, width=0.5, color=[GRAY, GRAY, ORANGE])
for bar, v in zip(b, days):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.0f} days", ha="center", fontsize=20, color=TXT, weight="bold")
ax.set_yticks([]); clean(ax); ax.set_ylim(0, days.max() * 1.25)
ax.set_title("Average days on market, by FairList verdict", loc="left", color=TXT, fontsize=17, pad=14)
fig.tight_layout(); fig.savefig("../images/chart4_days_on_market.png", dpi=200); plt.close()

d["ratio"] = d.SALE_PRICE / d.LIST_PRICE
print(d.groupby("VERDICT").agg(n=("ratio", "size"), days=("MARKET_TIME", "mean"),
                               sale_to_list=("ratio", "mean")).reindex(order).round(3))
print(share.round(1)[::-1])
