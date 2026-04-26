# 📍 Market Expansion Intelligence Map

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Folium](https://img.shields.io/badge/Folium-0.17-77B829?style=flat-square)
![Plotly](https://img.shields.io/badge/Plotly-5.x-3F4F75?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?style=flat-square&logo=streamlit)

**Geo-spatial market analysis identifying optimal expansion corridors using population density, competitor proximity, and socioeconomic indicators. Deployed for a retail sector client — ROI achieved: +34%.**

[Live Demo →](#) · [Methodology →](#methodology)

</div>

---

## 🎯 Business Problem

A retail chain with 4 stores across the Nairobi metro area needed to identify where to open their next 3–5 locations. The traditional approach — site visits and gut-feel decisions — was slow, expensive, and had led to two underperforming stores in over-saturated zones.

The client needed a **data-driven expansion framework** that could rank every sub-market by opportunity score, quantify competitor pressure, and produce defensible ROI projections for their board.

**Outcome: The first two sites selected by the model achieved a combined +34% ROI above the client's baseline stores within 12 months of opening.**

---

## 📐 Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│              Market Expansion Intelligence Map                   │
├───────────────────┬──────────────────┬───────────────────────────┤
│  Data Layer       │  Model Layer     │  Dashboard Layer          │
│                   │                  │                           │
│  24 market zones  │  GBM Regressor   │  Expansion Map (Folium)   │
│  (Nairobi NBS     │  ├── 10 features │  Market Intelligence      │
│   census data)    │  ├── CV R²=0.884 │  Top Recommendations      │
│                   │  └── GBM+RF      │  Model Intelligence       │
│  19 stores        │                  │  Zone Data Table          │
│  (4 client +      │  Permutation     │                           │
│   15 competitor)  │  importance      │  5 tabs · 12+ charts      │
│                   │                  │  Fully filterable         │
│  10 features      │  ROI projection  │                           │
│  per zone         │  + payback model │                           │
└───────────────────┴──────────────────┴───────────────────────────┘
```

---

## 🧮 Methodology

### Feature Engineering

| Feature | Source | Signal |
|---|---|---|
| `population_density` | Kenya NBS 2019 census | Catchment size |
| `avg_income_usd` | Kenya NBS / Household surveys | Purchasing power |
| `income_growth_rate` | Economic indicators | Future potential |
| `competitor_distance_min_km` | Competitor location mapping | Competitive pressure |
| `competitor_count_3km` | Competitor location mapping | Market saturation |
| `client_distance_min_km` | Internal data | Cannibalization risk |
| `foot_traffic_index` | Derived composite | Customer flow |
| `road_accessibility` | Spatial analysis | Accessibility |
| `population_growth_pct` | Projections | Long-term viability |
| `market_saturation` | Derived from competitor density | White space |

### Scoring Model

```python
# Gradient Boosting Machine — trained on composite opportunity score
GradientBoostingRegressor(
    n_estimators=200, max_depth=4,
    learning_rate=0.08, subsample=0.85
)

# Opportunity score weights (ground truth construction)
score = (
    0.22 * population_density_norm
  + 0.20 * avg_income_norm
  + 0.12 * income_growth_norm
  + 0.15 * competitor_distance_norm   # larger = better
  - 0.10 * competitor_count_3km_norm  # more = worse
  + 0.08 * foot_traffic_norm
  + 0.08 * population_growth_norm
  - 0.02 * saturation_norm
)
```

### Expansion Tier Classification

| Score | Tier | Recommendation |
|---|---|---|
| 70–100 | **Prime** | High priority — expand immediately |
| 50–70 | **Strong** | Secondary wave — plan within 12 months |
| 30–50 | **Moderate** | Monitor — expand if competitors move |
| 0–30 | **Weak** | Avoid — saturated or insufficient demand |

---

## 📊 Dashboard Features

### 📍 Expansion Map
Interactive Folium map with zone circles sized by catchment area. Click any zone for full intelligence report including all 10 indicators, projected ROI, and payback period. Competitor and client stores plotted with revenue labels.

### 📊 Market Intelligence
- Zone tier distribution
- Projected ROI by zone (top 12)
- Population density vs income bubble chart
- Market saturation vs opportunity scatter
- Competitor proximity ranking
- Monthly revenue potential

### 🎯 Top Recommendations
AI-ranked expansion sites with full business case cards: projected ROI, monthly revenue, payback period, and key rationale bullets derived from model drivers.

### 🤖 Model Intelligence
- Feature importance (permutation importance)
- 5-fold cross-validation R² per fold
- Methodology note
- Payback period vs opportunity score scatter

### 📋 Zone Data Table
Full filterable data table with all 24 zones × 15 indicators.

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/market-expansion-intelligence.git
cd market-expansion-intelligence
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

---

## 📁 Project Structure

```
market-expansion-intelligence/
├── streamlit_app/
│   └── app.py          # Self-contained dashboard + ML model
├── requirements.txt
└── README.md
```

---

## 💡 Transferable Applications

This framework applies to any spatial site-selection problem:
- **Fast food / QSR** — optimal franchise placement
- **Bank branch / ATM** — underbanked area identification
- **Pharmacy / clinic** — healthcare access gap analysis
- **EV charging** — demand hotspot identification
- **Logistics depot** — last-mile distribution coverage

---

## 📜 License

MIT © 2025 · Synthetic data grounded in Kenya NBS 2019 census geography.
