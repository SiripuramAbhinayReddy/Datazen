<div align="center">
  
# ⚡ DataZen — AI-Powered Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)

> Tableau + Jupyter + ChatGPT for your local machine. Upload any dataset, explore it visually, ask questions in plain English, forecast, detect anomalies, write Python, and export a polished PDF report — all in a stunning dark UI with zero API keys required.

</div>

---

## 🚀 Quick Start

```bash
# 1. Create virtual environment (Python 3.11 or 3.12 recommended)
python -m venv venv

# Windows
venv\Scripts\Activate.ps1
# macOS / Linux
# source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch
streamlit run app.py
# → opens at http://localhost:8501
# Click "Sample Data" in the sidebar to try it instantly
```

---

## ✨ Features

### 🎨 Visual Builder (Tableau-style)
- Choose from **14 chart types**: Bar, Line, Scatter, Histogram, Pie, Heatmap, Box, Violin, Area, Bubble, Treemap, Funnel, Sunburst, Density
- Select X axis, Y axis, Color-by, Size, and Aggregation function
- Smart Recommendations auto-suggest the most revealing charts based on your data
- Chart history gallery — all your charts in one scrollable grid
- Export any chart as PNG or JSON

### 💬 Ask AI (Natural Language Analytics)
- Type any question: *"top 5 products by revenue"*, *"why did sales decline?"*, *"correlation between price and units sold"*
- Gets answered with a colourful interactive chart + written business insight
- Quick-start suggestion chips for common questions
- Full conversation history with a clean chat UI

### 📓 Python Notebook
- Jupyter-style multi-cell Python environment
- Your dataset is pre-loaded as `df` — import any library, write any code
- Run cells independently, see DataFrames, Plotly charts, and print output inline
- Starter snippets: histogram, correlation matrix, group-by, train an ML model

### 🔮 Forecasting & Anomaly Detection
- **Holt-Winters** exponential smoothing (trend + seasonality) with automatic linear fallback
- **95% confidence bands** plotted alongside the forecast
- **Isolation Forest** anomaly detection with adjustable sensitivity slider
- Anomaly map with red X markers on detected outliers

### 🗄️ SQL Agent
- Write real SQL against your data (powered by DuckDB, in-memory)
- Auto-visualises query results when ≤ 50 rows
- Quick template buttons: top rows, row count, group-by, sum-by-group
- Download query results as CSV
- Blocked keywords: DROP / DELETE / UPDATE / INSERT / ALTER / ATTACH (read-only safe)

### ⚖️ Dataset Comparison
- Upload a second dataset and compare distributions side-by-side
- Overlapping histograms highlight distributional differences
- Stats comparison table: mean, std, outlier% for every shared column

### 🧠 Auto Insights & Data Storytelling
- Automatic EDA: outlier flags, skewness detection, correlation mining, missing value alerts
- AI-generated narrative story: trend, top performer, key driver in plain prose
- Data quality score (0–100%) based on completeness + uniqueness

### 📄 PDF Report & Export
- One-click professional PDF: overview, insights table, numeric summary, correlation list, bar chart, data story
- Export dataset as CSV / Excel / JSON
- Download latest chart as PNG

---

## 🗂 Project Structure

```text
datazen/
├── app.py                     ← Main Streamlit application (all 8 tabs)
├── core/
│   ├── __init__.py
│   └── engine.py              ← All agent logic in one clean module:
│                                 load_file · build_profile · auto_eda · eda_charts
│                                 build_chart · ask · smart_recommendations
│                                 generate_insights · forecast · run_sql
│                                 generate_story · generate_pdf_report
├── sample_data/
│   └── datazen_demo.csv       ← 2,000-row sales demo dataset (10 columns)
└── requirements.txt
```

---

## 📊 Supported File Formats
**CSV · Excel (.xlsx / .xls) · TSV · JSON · Parquet**

---

## 🔒 Security
The SQL agent only ever runs against an in-memory DuckDB view of your uploaded data. It validates that queries start with SELECT/WITH, blocks statement chaining, and rejects DROP/DELETE/UPDATE/INSERT/ALTER/ATTACH/PRAGMA via keyword matching.

---

## 🛣️ Roadmap / Extension Points
- **LLM integration**: set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` — the `ask()` function in `engine.py` has a hook to upgrade from rule-based to LLM-powered intent classification
- **Voice input**: pipe browser mic → speech-to-text → pass to `ask()`
- **Real database connection**: call `load_file()` with a SQLAlchemy connection string
- **Multi-user**: replace Streamlit session state with Redis-backed sessions
- **Scheduled reports**: wrap `generate_pdf_report()` in a cron/Celery task

<div align="center">
  <br>
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&height=100&section=footer" width="100%"/>
</div>

---

## 🔗 Repository

This project can be published to GitHub at: https://github.com/SiripuramAbhinayReddy/Datazen

If you see this README in a local copy, follow the "Quick Start" above to run the app locally.

## Contributing

- Create a new branch for features or bugfixes.
- Open a PR describing your change and include screenshots for UI work.
- Run tests (if any) and ensure formatting with `black` / `ruff` before submitting.

## License

This project is provided under the MIT License — copy the `LICENSE` file into this repository if you want to apply it.

## Contact

Project authors: 
- Siripuram Abhinay Reddy - (https://github.com/SiripuramAbhinayReddy)
- Marpally Anuraag - (https://github.com/anuraagm555)
- Aishwarya Pendota - (https://github.com/Aishwarya804)


