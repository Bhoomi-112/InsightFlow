# InsightFlow

An interactive Exploratory Data Analysis (EDA) dashboard built with **Dash**, **Plotly**, and **Pandas**. Upload your own CSV/Excel for instant auto-EDA, or explore the real **Zomato Indian restaurants** dataset (8,600+ records).

## Features

### Upload Mode
- Drag-and-drop CSV or Excel upload
- Auto-generated summary statistics, missing value analysis
- Interactive histograms, boxplots, bar charts, pie charts
- Correlation heatmaps
- One-click HTML report export with embedded Plotly charts

### Zomato Explorer Mode
- Real dataset of 8,652 Indian restaurants across 43 cities
- Filter by city
- 7 analysis tabs: Ratings, Cost, Cuisines, Online & Booking, Top Restaurants, Cities, Cross Analysis
- Key insights and correlation analysis
- Downloadable HTML report

## Tech Stack
- **Dash** (Plotly) — interactive web app framework
- **Plotly Express** — beautiful, interactive charts
- **Pandas / NumPy** — data processing
- **Dash Bootstrap Components** — responsive layout
- **Inter font** — clean typography

## Installation

```bash
git clone https://github.com/Bhoomi-112/InsightFlow.git
cd InsightFlow
pip install -r requirements.txt
python app.py
```

Open **http://localhost:8050** in your browser.

## Dataset
The Zomato dataset is auto-downloaded from a public GitHub mirror on first run (8,652 Indian restaurant records with ratings, cost, cuisines, location, and more).

## License
MIT