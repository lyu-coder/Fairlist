# FairList: AI home fair-price checker for Greater Boston

FairList tells a home buyer whether a listing is **overpriced, fair, or underpriced**, and why. An XGBoost model trained on 1,521 MLS sales across five Greater Boston cities estimates each home's fair value. The app compares that value with the list price, using a ±10% fair band.

**Live demo:** https://claude.ai/artifact/DjpY4kBAUCXy2FfX5P2Ahj

Final project for BUS/FIN 241A, *Machine Learning and Data Analysis for Business and Finance*, Brandeis International Business School, Fall 2026. The project was presented as an investor pitch on December 10, 2026.

![Predicted vs. actual sale price](images/chart3_pred_vs_actual.png)

## Results

The scores are from 5-fold cross-validation, so every prediction comes from a model that never saw that home.

| Model | R² (sale price) | Mean abs. error | Median abs. % error | Within ±10% |
| --- | --- | --- | --- | --- |
| Linear (Ridge) | 0.73 | $151K | 11.7% | 43% |
| Random Forest | 0.79 | $134K | 10.1% | 50% |
| **XGBoost** | **0.84** | **$119K** | **9.2%** | **53%** |

Homes that FairList flags as overpriced stayed on the market about a week longer and sold below list price. Homes it flags as underpriced sold above list.

![Model comparison](images/chart1_model_comparison.png)

## How it works

1. **Data.** We started with 1,562 MLS sales (2024–25) in Boston, Cambridge, Quincy, Malden, and Waltham. Cleaning fixed ZIP codes, parsed bathroom counts, and removed impossible values and the top and bottom 1% of price per square foot, which left 1,521 homes.
2. **Model.** The model uses size, beds, baths, year built, parking, in-unit laundry, property type, city, and ZIP. It predicts log sale price. We compared Ridge, Random Forest, and XGBoost.
3. **App.** The trained XGBoost trees are exported to JSON and evaluated in the browser by `web/predict.js`. The app needs no server and no login. Users can pick a recent sale, search an address, type in details, or paste listing text from Zillow or Redfin. The paste feature uses rule-based text matching. The pricing model is the AI.
4. **Explanation.** The "Why this value" bars change one feature at a time to the city's typical value. Each bar shows how much that feature moves the estimate.

## Repository layout

```
data/        MLS data (not included, see below)
src/         train.py (clean + train + evaluate), export_model.py (model to JSON for the web), charts.py
notebooks/   FairList_model.ipynb, the modeling walkthrough
results/     metrics.json, feature importance
images/      charts used in the presentation
web/         the web app: index.html, predict.js, model.json, homes.json, intro video, fonts
slides/      final presentation deck (FairList_ML_Final.pptx)
```

## Run it

```bash
pip install -r requirements.txt
# put the MLS export at data/data_raw.csv
cd src
python train.py          # cleans the data, compares the three models, saves metrics and predictions
python export_model.py   # exports XGBoost to web/model.json and the lookup table to web/homes.json
python charts.py         # redraws the charts in images/
```

To open the app locally, serve the `web/` folder and open http://localhost:8000:

```bash
cd web && python -m http.server 8000
```

## Data

The raw MLS data comes from MLS PIN and is not included in this repository, because MLS terms restrict redistribution. `web/homes.json` holds the per-home lookup table that the demo uses.

## Tools

Python (pandas, scikit-learn, XGBoost, matplotlib), Jupyter, HTML/CSS/JavaScript, Claude (coding assistant), and HeyGen (AI intro video).

## Team

| Name | Role | Responsibilities |
| --- | --- | --- |
| Yining Xu | CEO (Vision) | Opening, problem, business model and the ask |
| Xing Lyu | Solution Architect (Product) | Built the website and ran the live demo |
| Fengyuan He | CTO (Model) | Data, XGBoost model, evidence and roadmap |
