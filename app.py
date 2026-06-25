"""
DataZen — AI-Powered Data Analytics Platform
The Tableau + Jupyter + ChatGPT of your local machine.

Run:
    streamlit run app.py
"""
from __future__ import annotations
import os, sys, io, traceback, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Page config MUST be first ─────────────────────────────────────────────────
st.set_page_config(
    page_title="DataZen — AI Analytics Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.engine import (
    load_file, build_profile, auto_eda, eda_charts, ask, build_chart,
    smart_recommendations, generate_insights, forecast, run_sql,
    generate_story, generate_pdf_report, CHART_TYPES, GRADIENT, PALETTE
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS  — dark glassmorphism theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: #0a0a1a;
    color: #e2e8f0;
}

/* Main background */
.stApp { background: linear-gradient(135deg, #0a0a1a 0%, #0f0f2e 50%, #0a0a1a 100%); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d2b 0%, #12122e 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2);
}
[data-testid="stSidebar"] * { color: #c4c9e8 !important; }

/* Cards */
.dz-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
    transition: border-color 0.2s, transform 0.2s;
}
.dz-card:hover { border-color: rgba(99,102,241,0.5); transform: translateY(-1px); }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.12) 0%, rgba(139,92,246,0.08) 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    text-align: center;
}
.metric-val { font-size: 2rem; font-weight: 700; color: #a5b4fc; line-height: 1.1; }
.metric-lbl { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.3rem; }
.metric-delta-pos { color: #34d399; font-size: 0.8rem; }
.metric-delta-neg { color: #f87171; font-size: 0.8rem; }

/* Insight badges */
.insight-info    { border-left: 4px solid #6366f1; background: rgba(99,102,241,0.08); border-radius: 0 10px 10px 0; padding: 0.7rem 1rem; margin: 0.4rem 0; }
.insight-warning { border-left: 4px solid #f59e0b; background: rgba(245,158,11,0.08); border-radius: 0 10px 10px 0; padding: 0.7rem 1rem; margin: 0.4rem 0; }
.insight-success { border-left: 4px solid #10b981; background: rgba(16,185,129,0.08); border-radius: 0 10px 10px 0; padding: 0.7rem 1rem; margin: 0.4rem 0; }

/* Recommendation cards */
.rec-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    cursor: pointer;
    transition: all 0.2s;
}
.rec-card:hover { border-color: rgba(99,102,241,0.4); background: rgba(99,102,241,0.06); }
.rec-type { font-size: 0.7rem; color: #818cf8; text-transform: uppercase; letter-spacing: 0.08em; }
.rec-title { font-size: 0.95rem; font-weight: 600; color: #e2e8f0; margin: 0.2rem 0; }
.rec-desc { font-size: 0.82rem; color: #94a3b8; }

/* Chat bubbles */
.chat-user {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    border-radius: 18px 18px 4px 18px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0 0.5rem auto;
    max-width: 75%;
    color: white;
    font-size: 0.9rem;
}
.chat-ai {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 18px 18px 18px 4px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0;
    max-width: 85%;
    font-size: 0.9rem;
}

/* Tab styling */
[data-baseweb="tab-list"] { background: rgba(255,255,255,0.03) !important; border-radius: 12px; gap: 4px; }
[data-baseweb="tab"] { color: #94a3b8 !important; border-radius: 8px !important; font-weight: 500 !important; }
[aria-selected="true"] { background: linear-gradient(135deg,#4f46e5,#7c3aed) !important; color: white !important; }

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(79,70,229,0.3) !important;
}
.stButton>button:hover { transform: translateY(-1px) !important; box-shadow: 0 6px 20px rgba(79,70,229,0.4) !important; }

/* Selectbox, inputs */
[data-baseweb="select"] > div { background: rgba(255,255,255,0.05) !important; border-color: rgba(99,102,241,0.3) !important; border-radius: 8px !important; }
.stTextInput > div > div > input, .stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.05) !important;
    border-color: rgba(99,102,241,0.3) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* Plotly chart borders */
[data-testid="stPlotlyChart"] { border-radius: 16px; overflow: hidden; border: 1px solid rgba(99,102,241,0.15); }

/* Drag-drop zone */
.drag-zone {
    border: 2px dashed rgba(99,102,241,0.4);
    border-radius: 14px;
    padding: 1.2rem;
    text-align: center;
    background: rgba(99,102,241,0.04);
    color: #818cf8;
    margin: 0.5rem 0;
    font-size: 0.85rem;
}

/* Code editor */
.stCodeBlock { border-radius: 12px; border: 1px solid rgba(99,102,241,0.2); }

/* Header gradient text */
.gradient-text {
    background: linear-gradient(135deg, #818cf8, #c084fc, #fb7185);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 800;
    font-size: 2.4rem;
    line-height: 1.1;
}
.sub-text { color: #64748b; font-size: 1rem; margin-top: 0.3rem; }

/* Quality badge */
.quality-badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.quality-high { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.3); }
.quality-med  { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }
.quality-low  { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.4); border-radius: 3px; }

/* Dataframe */
[data-testid="stDataFrame"] { border-radius: 12px; border: 1px solid rgba(99,102,241,0.15); overflow: hidden; }

/* Divider */
hr { border-color: rgba(99,102,241,0.12) !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for key, default in [
    ("df", None), ("profile", None), ("chat", []),
    ("nb_cells", [{"code": "# Write Python here — 'df' is your dataset\ndf.head()", "output": ""}]),
    ("viz_history", []), ("compare_df", None), ("compare_profile", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

SAMPLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data", "datazen_demo.csv")

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<p style="font-size:1.5rem;font-weight:800;background:linear-gradient(135deg,#818cf8,#c084fc);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">⚡ DataZen</p>', unsafe_allow_html=True)
    st.caption("AI-Powered Analytics Platform")
    st.divider()

    st.markdown("**📂 Load Dataset**")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON / Parquet",
                                 type=["csv","xlsx","xls","tsv","json","parquet"],
                                 label_visibility="collapsed")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Load File", use_container_width=True, disabled=uploaded is None):
            with st.spinner("Loading..."):
                try:
                    df, prof = load_file(uploaded, os.path.splitext(uploaded.name)[0])
                    st.session_state.df = df
                    st.session_state.profile = prof
                    st.session_state.chat = []
                    st.session_state.viz_history = []
                    st.success("Loaded!")
                except Exception as e:
                    st.error(f"{e}")
    with c2:
        if st.button("Sample Data", use_container_width=True):
            with st.spinner("Loading demo..."):
                df, prof = load_file(SAMPLE_PATH, "datazen_demo")
                st.session_state.df = df
                st.session_state.profile = prof
                st.session_state.chat = []
                st.session_state.viz_history = []
            st.success("Demo loaded!")

    if st.session_state.profile:
        p = st.session_state.profile
        st.divider()
        st.markdown("**📊 Active Dataset**")
        q = p["quality_score"]
        qclass = "quality-high" if q>=80 else "quality-med" if q>=60 else "quality-low"
        st.markdown(f'<span class="quality-badge {qclass}">Quality {q}%</span>', unsafe_allow_html=True)
        st.markdown(f"**`{p['name']}`**")
        st.caption(f"🗂 {p['rows']:,} rows  ·  {p['cols']} cols  ·  {p['memory_mb']} MB")
        with st.expander("📋 Column types"):
            for c, t in p["dtypes"].items():
                icon = "🔢" if "float" in t or "int" in t else "📅" if "datetime" in t else "🔤"
                st.caption(f"{icon} `{c}` — {t}")

        if st.button("🗑 Clear session", use_container_width=True):
            for k in ["df","profile","chat","viz_history","compare_df","compare_profile"]:
                st.session_state[k] = None if k in ["df","profile","compare_df","compare_profile"] else []
            st.rerun()

    st.divider()
    llm_on = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    st.caption(f"🤖 LLM: {'✅ connected' if llm_on else '⚙️ rule-based mode'}")
    st.caption("Built with ❤️ by DataZen")

# ══════════════════════════════════════════════════════════════════════════════
# LANDING PAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    st.markdown('<h1 class="gradient-text">DataZen Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-text">Your AI-powered analytics platform — drag, drop, explore, and discover insights at the speed of thought.</p>', unsafe_allow_html=True)
    st.markdown("---")
    cols = st.columns(4)
    features = [
        ("🎨","Visual Builder","Drag columns onto axes — bar, line, scatter, violin, treemap, sunburst and more"),
        ("💬","Ask in English","Type any business question and get a chart + written insight instantly"),
        ("🔮","Forecasting","Holt-Winters time-series forecasting with confidence bands"),
        ("📓","Code Notebook","Jupyter-style Python environment — your dataset is preloaded as `df`"),
        ("🧠","AI Insights","Automatic EDA, outlier detection, correlation mining, data storytelling"),
        ("🔍","SQL Agent","Write SQL against your data (DuckDB-powered, read-only safe)"),
        ("📊","Smart Recs","AI recommends the most revealing charts based on your data structure"),
        ("📄","PDF Export","One-click professional report with charts, insights and narrative"),
    ]
    for i,(icon,title,desc) in enumerate(features):
        with cols[i%4]:
            st.markdown(f'<div class="dz-card"><div style="font-size:2rem">{icon}</div><div style="font-weight:600;color:#c4b5fd;margin:0.4rem 0">{title}</div><div style="font-size:0.8rem;color:#64748b">{desc}</div></div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<p style="text-align:center;color:#64748b">👈 Upload a file or click <b>Sample Data</b> in the sidebar to begin</p>', unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP — tabs
# ══════════════════════════════════════════════════════════════════════════════
df = st.session_state.df
p  = st.session_state.profile
nc = p["numeric_columns"]
cc = p["categorical_columns"]
dc = p["datetime_columns"]

tab_home, tab_viz, tab_ai, tab_sql, tab_fc, tab_nb, tab_compare, tab_report = st.tabs([
    "🏠 Overview",
    "🎨 Visual Builder",
    "💬 Ask AI",
    "🗄️ SQL",
    "🔮 Forecast",
    "📓 Notebook",
    "⚖️ Compare",
    "📄 Report",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW / AUTO EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_home:
    # KPI row
    kpi_cols = st.columns(5)
    kpis = [
        ("Rows", f"{p['rows']:,}", None),
        ("Columns", str(p['cols']), None),
        ("Quality", f"{p['quality_score']}%", "high" if p['quality_score']>=80 else "med"),
        ("Missing", f"{p['missing_total']:,}", "warn" if p['missing_total']>0 else None),
        ("Size", f"{p['memory_mb']} MB", None),
    ]
    for col, (lbl, val, flag) in zip(kpi_cols, kpis):
        color = "#34d399" if flag=="high" else "#fbbf24" if flag in ("med","warn") else "#a5b4fc"
        col.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{color}">{val}</div><div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Insights + Recommendations side by side
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### 🧠 Auto Insights")
        insights = generate_insights(df, p)
        for ins in insights:
            css = f"insight-{ins.get('severity','info')}"
            st.markdown(f'<div class="{css}">{ins["icon"]} {ins["text"]}</div>', unsafe_allow_html=True)

    with right:
        st.markdown("### 💡 Smart Recommendations")
        recs = smart_recommendations(df, p)
        for rec in recs:
            if st.button(f"{rec['type']} · {rec['title']}", key=f"rec_{rec['title']}", use_container_width=True):
                act = rec["action"]
                chart_type_map = {"bar":"Bar","line":"Line","scatter":"Scatter","area":"Area","box":"Box","violin":"Violin","heatmap":"Heatmap","pie":"Pie"}
                st.session_state["_quick_chart"] = {"type": chart_type_map.get(act[0],"Bar"), "x": act[1], "y": act[2]}
                st.toast(f"Chart ready in Visual Builder tab! ⚡", icon="🎨")

    st.markdown("---")
    st.markdown("### 📊 Auto-Generated Charts")
    with st.spinner("Building EDA charts..."):
        figs = eda_charts(df)
    for i in range(0, len(figs), 2):
        cols2 = st.columns(2)
        for col2, (name, fig) in zip(cols2, figs[i:i+2]):
            with col2:
                st.plotly_chart(fig, use_container_width=True, key=f"eda_{name}_{i}")

    st.markdown("---")
    st.markdown("### 🗂 Data Preview")
    search = st.text_input("🔍 Filter rows (search any column)", key="preview_search", placeholder="Type to filter...")
    preview_df = df
    if search:
        mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        preview_df = df[mask]
    st.dataframe(preview_df.head(100), use_container_width=True, height=320)
    st.caption(f"Showing {min(100,len(preview_df)):,} of {len(preview_df):,} matching rows")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VISUAL BUILDER (Tableau-style)
# ══════════════════════════════════════════════════════════════════════════════
with tab_viz:
    st.markdown("### 🎨 Visual Builder")
    st.caption("Select axes and chart type — like Tableau, but in seconds.")

    # Pre-fill from smart rec click
    qc = st.session_state.get("_quick_chart", {})

    ctrl_cols = st.columns([2, 2, 2, 2, 1])

    with ctrl_cols[0]:
        chart_type = st.selectbox("📊 Chart Type", CHART_TYPES,
            index=CHART_TYPES.index(qc.get("type","Bar")) if qc.get("type") in CHART_TYPES else 0,
            key="viz_chart_type")

    all_cols = p["columns"]
    with ctrl_cols[1]:
        x_col = st.selectbox("⬅️ X Axis / Category",
            [None] + cc + nc + dc,
            index=([None]+cc+nc+dc).index(qc["x"]) if qc.get("x") in cc+nc+dc else 0,
            key="viz_x")
    with ctrl_cols[2]:
        y_col = st.selectbox("⬆️ Y Axis / Value",
            [None] + nc,
            index=([None]+nc).index(qc["y"]) if qc.get("y") in nc else 0,
            key="viz_y")
    with ctrl_cols[3]:
        color_col = st.selectbox("🎨 Color By", [None] + cc + nc, key="viz_color")
    with ctrl_cols[4]:
        agg_func = st.selectbox("∑ Agg", ["sum","mean","count","max","min"], key="viz_agg")

    # Size (for bubble)
    adv_row = st.columns([2, 2, 4])
    with adv_row[0]:
        size_col = st.selectbox("⚪ Size (bubble)", [None] + nc, key="viz_size")
    with adv_row[1]:
        custom_title = st.text_input("✏️ Custom title", placeholder="Leave blank for auto", key="viz_title")
    with adv_row[2]:
        # Drag-and-drop column guide
        if cc or nc:
            st.markdown('<div class="drag-zone">📦 <b>Available columns</b> — select from dropdowns above<br>'
                        + " · ".join([f'<code style="color:#a5b4fc">{c}</code>' for c in (cc+nc+dc)[:12]])
                        + ("..." if len(all_cols)>12 else "")
                        + "</div>", unsafe_allow_html=True)

    build_col, save_col = st.columns([1, 5])
    with build_col:
        build_clicked = st.button("⚡ Build Chart", use_container_width=True)

    if build_clicked or qc:
        st.session_state.pop("_quick_chart", None)
        with st.spinner("Rendering..."):
            try:
                fig = build_chart(df, chart_type,
                                  x_col=x_col, y_col=y_col,
                                  color_col=color_col, size_col=size_col,
                                  agg_func=agg_func,
                                  title=custom_title or None)
                st.plotly_chart(fig, use_container_width=True, key="main_viz")
                entry = {"type": chart_type, "x": x_col, "y": y_col, "color": color_col, "fig": fig}
                if entry not in st.session_state.viz_history:
                    st.session_state.viz_history.append(entry)
            except Exception as e:
                st.error(f"Chart error: {e}")

    # Chart history gallery
    if st.session_state.viz_history:
        st.markdown("---")
        st.markdown("#### 🗂 Chart History")
        history_cols = st.columns(min(3, len(st.session_state.viz_history)))
        for i, h in enumerate(reversed(st.session_state.viz_history[-6:])):
            with history_cols[i % 3]:
                st.caption(f"{h['type']} · {h['y'] or ''} by {h['x'] or ''}")
                st.plotly_chart(h["fig"], use_container_width=True, key=f"hist_{i}")

    st.markdown("---")
    st.markdown("#### 🌈 Chart Type Gallery")
    gallery_type = st.selectbox("Preview chart type", CHART_TYPES, key="gallery_type")
    if nc and cc:
        g_x = cc[0]; g_y = nc[0]
    elif nc:
        g_x = None; g_y = nc[0]
    else:
        g_x = g_y = None
    if g_y:
        with st.spinner("Previewing..."):
            try:
                gfig = build_chart(df, gallery_type, x_col=g_x, y_col=g_y,
                                   title=f"{gallery_type} preview with your data")
                st.plotly_chart(gfig, use_container_width=True, key="gallery_preview")
            except Exception as e:
                st.info(f"Can't preview {gallery_type} with the current columns: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ASK AI
# ══════════════════════════════════════════════════════════════════════════════
with tab_ai:
    st.markdown("### 💬 Ask Anything About Your Data")
    st.caption("Natural language → chart + written insight. No SQL or code needed.")

    # Suggestion chips
    suggestions = [
        f"Top 5 {cc[0] if cc else 'groups'} by {nc[0] if nc else 'value'}",
        f"Show {nc[0] if nc else 'metric'} trend over time",
        f"Correlation between {nc[0] if len(nc)>0 else 'x'} and {nc[1] if len(nc)>1 else 'y'}",
        f"Distribution of {nc[0] if nc else 'value'}",
        f"Why did {nc[0] if nc else 'metric'} change?",
        "Detect anomalies",
        "Describe this dataset",
        f"Composition of {nc[0] if nc else 'metric'} by {cc[0] if cc else 'category'}",
    ]
    chip_cols = st.columns(4)
    for i, sug in enumerate(suggestions[:8]):
        with chip_cols[i % 4]:
            if st.button(sug, key=f"chip_{i}", use_container_width=True):
                st.session_state["_ai_question"] = sug

    st.markdown("---")

    # ML Prediction helper
    with st.expander("Robot Try ML Prediction - ask like a data scientist"):
        st.markdown(
            "Type questions like:\n"
            "- *if units_sold=10 and unit_price=200 what would the revenue be*\n"
            "- *predict revenue if marketing_spend=800 and units_sold=8*\n"
            "- *if i have 7 bedrooms and sqft=10292 what could be the probable price*\n\n"
            "DataZen trains a **Gradient Boosting** model on your dataset and returns a prediction "
            "with feature importance chart and R2 accuracy score."
        )
        if nc:
            pred_target = st.selectbox("Target column to predict", nc, key="pred_target_hint")
            feat_inputs = {}
            feat_cols_p = [c for c in nc+cc if c != pred_target][:6]
            fcols_row = st.columns(min(3, len(feat_cols_p)) or 1)
            for i, fc in enumerate(feat_cols_p):
                with fcols_row[i % len(fcols_row)]:
                    if fc in nc:
                        feat_inputs[fc] = st.number_input(fc, value=float(df[fc].median()), key=f"pred_{fc}")
                    else:
                        opts = df[fc].dropna().unique().tolist()
                        feat_inputs[fc] = st.selectbox(fc, opts, key=f"pred_{fc}")
            if st.button("Predict Now", key="predict_btn", use_container_width=True):
                from core.engine import train_predictor, predict_from_input, _MODEL_CACHE, _style_fig
                with st.spinner("Training model and predicting..."):
                    try:
                        ck = f"{id(df)}_{pred_target}"
                        if ck not in _MODEL_CACHE:
                            _MODEL_CACHE[ck] = train_predictor(df, pred_target)
                        mi = _MODEL_CACHE[ck]
                        pred_text = predict_from_input(mi, feat_inputs)
                        imp_df2 = pd.DataFrame(mi["importances"], columns=["Feature","Importance"])
                        fig_imp = px.bar(imp_df2, x="Importance", y="Feature", orientation="h",
                                         title=f"Feature importance for {pred_target}",
                                         color="Importance", color_continuous_scale="Viridis",
                                         template="plotly_dark")
                        _style_fig(fig_imp)
                        st.success(f"{pred_text}  |  {mi['score_label']}: {mi['score']:.3f}")
                        st.plotly_chart(fig_imp, use_container_width=True, key="pred_imp_chart")
                    except Exception as e:
                        st.error(f"Prediction error: {e}")

    st.markdown("---")

    # Chat history
    for i, turn in enumerate(st.session_state.chat):
        if turn["role"] == "user":
            st.markdown(f'<div class="chat-user">🙋 {turn["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-ai">⚡ {turn["content"]}</div>', unsafe_allow_html=True)
            if turn.get("chart") is not None:
                st.plotly_chart(turn["chart"], use_container_width=True, key=f"chat_chart_{i}")
            if turn.get("table") is not None and isinstance(turn["table"], pd.DataFrame):
                st.dataframe(turn["table"].head(20), use_container_width=True, key=f"chat_table_{i}")

    # Input
    prefill = st.session_state.pop("_ai_question", "")
    question = st.chat_input("Ask a question about your data...")
    if not question and prefill:
        question = prefill

    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.spinner("🤔 Analyzing..."):
            result = ask(question, df, p)
        st.session_state.chat.append({
            "role": "assistant",
            "content": result["answer"],
            "chart": result.get("chart"),
            "table": result.get("table"),
        })
        st.rerun()

    if st.session_state.chat:
        if st.button("🗑 Clear conversation", key="clear_chat"):
            st.session_state.chat = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SQL AGENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_sql:
    st.markdown("### 🗄️ SQL Query Agent")
    st.markdown('<div class="dz-card">Your dataset is available as the table <code style="color:#a5b4fc">data</code>. Only <b>SELECT</b> statements are allowed — DROP/DELETE/UPDATE/INSERT are blocked for safety.</div>', unsafe_allow_html=True)

    # Quick template buttons
    st.markdown("**Quick templates:**")
    tmpl_cols = st.columns(4)
    templates = {
        "Top 10 rows": "SELECT * FROM data LIMIT 10",
        "Row count": "SELECT COUNT(*) as total_rows FROM data",
        f"Group by {cc[0] if cc else 'col'}": f'SELECT "{cc[0] if cc else "col"}", COUNT(*) as count FROM data GROUP BY "{cc[0] if cc else "col"}" ORDER BY count DESC' if cc else "SELECT * FROM data LIMIT 5",
        f"Sum {nc[0] if nc else 'val'} by group": f'SELECT "{cc[0]}", SUM("{nc[0]}") as total FROM data GROUP BY "{cc[0]}" ORDER BY total DESC' if cc and nc else "SELECT * FROM data LIMIT 5",
    }
    for i, (label, sql) in enumerate(templates.items()):
        with tmpl_cols[i]:
            if st.button(label, key=f"tmpl_{i}", use_container_width=True):
                st.session_state["_sql_prefill"] = sql

    default_sql = st.session_state.pop("_sql_prefill", f"SELECT * FROM data LIMIT 10")
    query = st.text_area("SQL Query", value=default_sql, height=130, key="sql_input",
                         help="Write any SELECT query against 'data'")

    run_col, explain_col = st.columns([1, 5])
    with run_col:
        run_sql_btn = st.button("▶ Run", use_container_width=True, key="run_sql_btn")

    if run_sql_btn:
        with st.spinner("Executing..."):
            try:
                result_df = run_sql(df, query)
                st.success(f"✅ Returned **{len(result_df):,} rows** × **{result_df.shape[1]} columns**")
                st.dataframe(result_df, use_container_width=True, height=380)

                # Auto-visualise result if small enough
                if len(result_df) <= 50 and result_df.shape[1] >= 2:
                    st.markdown("#### 📊 Auto-visualization of result")
                    r_nc = result_df.select_dtypes(include=np.number).columns.tolist()
                    r_cc = result_df.select_dtypes(exclude=np.number).columns.tolist()
                    if r_nc and r_cc:
                        af = build_chart(result_df, "Bar", r_cc[0], r_nc[0],
                                        title=f"Query result: {r_nc[0]} by {r_cc[0]}")
                        st.plotly_chart(af, use_container_width=True, key="sql_auto_chart")

                # Download result
                csv_bytes = result_df.to_csv(index=False).encode()
                st.download_button("⬇️ Download result CSV", csv_bytes,
                                   file_name="query_result.csv", mime="text/csv")
            except Exception as e:
                st.error(f"❌ {e}")

    with st.expander("📚 Column reference"):
        ref_df = pd.DataFrame({"Column": p["columns"], "Type": list(p["dtypes"].values())})
        st.dataframe(ref_df, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — FORECAST & ANOMALY
# ══════════════════════════════════════════════════════════════════════════════
with tab_fc:
    st.markdown("### 🔮 Forecasting & Anomaly Detection")

    fc_tab, anom_tab = st.tabs(["📈 Time Series Forecast", "⚠️ Anomaly Detection"])

    with fc_tab:
        if not dc or not nc:
            st.info("Need at least one date column and one numeric column to forecast.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            with f1: date_col = st.selectbox("📅 Date column", dc, key="fc_date")
            with f2: val_col  = st.selectbox("📊 Value column", nc, key="fc_val")
            with f3: periods  = st.number_input("Periods ahead", 7, 365, 30, 7, key="fc_periods")
            with f4: freq     = st.selectbox("Frequency", ["D","W","ME"], key="fc_freq",
                                              format_func=lambda x: {"D":"Daily","W":"Weekly","ME":"Monthly"}[x])

            if st.button("🚀 Generate Forecast", key="run_fc"):
                with st.spinner("Fitting model..."):
                    try:
                        fc_result = forecast(df, date_col, val_col, periods=int(periods), freq=freq)
                        st.markdown(f'<div class="dz-card">🎯 {fc_result["summary"]}<br><small style="color:#64748b">Model: {fc_result["method"].replace("_"," ").title()}</small></div>', unsafe_allow_html=True)
                        st.plotly_chart(fc_result["chart"], use_container_width=True, key="fc_chart")
                        with st.expander("📋 Forecast data table"):
                            st.dataframe(fc_result["forecast_df"], use_container_width=True)
                            csv = fc_result["forecast_df"].to_csv(index=False).encode()
                            st.download_button("⬇️ Download forecast CSV", csv, "forecast.csv", "text/csv")
                    except Exception as e:
                        st.error(f"Forecast error: {e}")

    with anom_tab:
        if not nc:
            st.info("Need at least one numeric column.")
        else:
            a1, a2, a3 = st.columns(3)
            with a1: anom_col = st.selectbox("Column to scan", nc, key="anom_col")
            with a2: contam   = st.slider("Sensitivity (contamination %)", 1, 20, 5, key="contam") / 100
            with a3: anom_dt  = st.selectbox("Date axis (optional)", [None]+dc, key="anom_date")

            if st.button("🔍 Detect Anomalies", key="run_anom"):
                with st.spinner("Running Isolation Forest..."):
                    try:
                        from sklearn.ensemble import IsolationForest
                        data = df[[anom_col]].dropna()
                        preds = IsolationForest(contamination=contam, random_state=42).fit_predict(data)
                        data = data.copy(); data["anomaly"] = preds == -1
                        n_anom = data["anomaly"].sum()

                        if anom_dt and anom_dt in df.columns:
                            x_vals = df.loc[data.index, anom_dt]
                        else:
                            x_vals = data.index

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=x_vals[~data["anomaly"].values], y=data[anom_col][~data["anomaly"].values],
                            mode="markers", name="Normal",
                            marker=dict(color="#6366f1", size=5, opacity=0.55)))
                        fig.add_trace(go.Scatter(
                            x=x_vals[data["anomaly"].values], y=data[anom_col][data["anomaly"].values],
                            mode="markers", name="⚠️ Anomaly",
                            marker=dict(color="#ef4444", size=12, symbol="x", line=dict(width=2,color="#fca5a5"))))
                        fig.update_layout(title=f"Anomaly Detection: {anom_col} — {n_anom} anomalies found",
                                          template="plotly_dark")
                        from core.engine import _style_fig
                        _style_fig(fig)

                        col_m1, col_m2, col_m3 = st.columns(3)
                        col_m1.metric("Anomalies found", n_anom)
                        col_m2.metric("Anomaly rate", f"{n_anom/len(data)*100:.1f}%")
                        col_m3.metric("Clean records", len(data)-n_anom)
                        st.plotly_chart(fig, use_container_width=True, key="anom_chart")

                        with st.expander(f"📋 View {n_anom} anomalous records"):
                            anom_rows = df.loc[data[data["anomaly"]].index]
                            st.dataframe(anom_rows, use_container_width=True)
                    except Exception as e:
                        st.error(f"Anomaly detection error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — PYTHON NOTEBOOK
# ══════════════════════════════════════════════════════════════════════════════
with tab_nb:
    st.markdown("### 📓 Python Notebook")
    st.markdown('<div class="dz-card">🐍 A Jupyter-style Python environment. Your dataset is preloaded as <code style="color:#a5b4fc">df</code>. You can import any library, build custom charts, run ML models, or transform data.</div>', unsafe_allow_html=True)

    nb_col1, nb_col2 = st.columns([4, 1])
    with nb_col2:
        if st.button("➕ Add cell", use_container_width=True):
            st.session_state.nb_cells.append({"code": "# New cell\n", "output": ""})
        if st.button("🗑 Clear all", use_container_width=True):
            st.session_state.nb_cells = [{"code": "df.head()", "output": ""}]

    # Starter snippets
    with st.expander("📦 Starter code snippets"):
        snippets = {
            "Dataset info": "print(df.shape)\nprint(df.dtypes)\ndf.describe()",
            "Quick histogram": f"import plotly.express as px\nfig = px.histogram(df, x='{nc[0] if nc else 'col'}', marginal='box', template='plotly_dark')\nfig.show()",
            "Correlation matrix": "import plotly.express as px\ncorr = df.select_dtypes(include='number').corr()\nfig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', template='plotly_dark')\nfig.show()",
            "Group by aggregation": f"result = df.groupby('{cc[0] if cc else 'col'}')['{nc[0] if nc else 'val'}'].agg(['mean','sum','count'])\nresult",
            "Filter rows": f"filtered = df[df['{nc[0] if nc else 'col'}'] > df['{nc[0] if nc else 'col'}'].median()]\nprint(filtered.shape)\nfiltered.head()",
            "Train a model": f"from sklearn.ensemble import RandomForestRegressor\nfrom sklearn.model_selection import train_test_split\n\nX = df[{str(nc[:3])}].dropna()\ny = X.pop('{nc[0] if nc else 'target'}')\nX_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)\nmodel = RandomForestRegressor(n_estimators=50,random_state=42)\nmodel.fit(X_train,y_train)\nprint('R² score:', model.score(X_test,y_test))",
        }
        for snip_name, snip_code in snippets.items():
            if st.button(f"📋 {snip_name}", key=f"snip_{snip_name}", use_container_width=True):
                st.session_state.nb_cells.append({"code": snip_code, "output": ""})
                st.rerun()

    # Render cells
    cells_to_delete = []
    for idx, cell in enumerate(st.session_state.nb_cells):
        st.markdown(f'<div style="background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.15);border-radius:12px;padding:0.8rem;margin-bottom:0.8rem">', unsafe_allow_html=True)
        header_c = st.columns([6, 1, 1])
        with header_c[1]:
            run_cell = st.button("▶ Run", key=f"run_cell_{idx}", use_container_width=True)
        with header_c[2]:
            if st.button("🗑", key=f"del_cell_{idx}", use_container_width=True):
                cells_to_delete.append(idx)

        new_code = st.text_area(f"Cell {idx+1}", value=cell["code"], height=140,
                                key=f"nb_code_{idx}", label_visibility="collapsed")
        st.session_state.nb_cells[idx]["code"] = new_code

        if run_cell:
            import io as _io, contextlib
            stdout_buf = _io.StringIO()
            local_ns = {"df": df.copy(), "pd": pd, "np": np, "px": px, "go": go, "st": st}
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    exec_result = None
                    lines = new_code.strip().split("\n")
                    # Execute all lines, capture last expression
                    exec("\n".join(lines[:-1]), local_ns) if len(lines)>1 else None
                    try:
                        exec_result = eval(lines[-1], local_ns)
                    except:
                        exec(lines[-1], local_ns)

                stdout_out = stdout_buf.getvalue()
                st.session_state.nb_cells[idx]["output"] = stdout_out
                st.session_state.nb_cells[idx]["exec_result"] = exec_result
                st.session_state.nb_cells[idx]["error"] = None
            except Exception as e:
                st.session_state.nb_cells[idx]["error"] = traceback.format_exc()

        # Display output
        cell_out = st.session_state.nb_cells[idx]
        if cell_out.get("error"):
            st.code(cell_out["error"], language="python")
        else:
            if cell_out.get("output"):
                st.code(cell_out["output"], language="text")
            result_val = cell_out.get("exec_result")
            if result_val is not None:
                if isinstance(result_val, go.Figure):
                    st.plotly_chart(result_val, use_container_width=True, key=f"nb_fig_{idx}")
                elif isinstance(result_val, pd.DataFrame):
                    st.dataframe(result_val.head(50), use_container_width=True)
                elif isinstance(result_val, pd.Series):
                    st.dataframe(result_val.to_frame().head(50), use_container_width=True)
                else:
                    st.write(result_val)
        st.markdown("</div>", unsafe_allow_html=True)

    for idx in reversed(cells_to_delete):
        st.session_state.nb_cells.pop(idx)
    if cells_to_delete:
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — DATASET COMPARISON (unique feature)
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown("### ⚖️ Dataset Comparison")
    st.caption("Upload a second dataset to compare distributions, metrics, and trends side-by-side.")

    comp_upload = st.file_uploader("Upload comparison dataset", type=["csv","xlsx","json","parquet"],
                                    key="comp_upload", label_visibility="collapsed")
    if comp_upload:
        try:
            df2, p2 = load_file(comp_upload, os.path.splitext(comp_upload.name)[0])
            st.session_state.compare_df   = df2
            st.session_state.compare_profile = p2
            st.success(f"Loaded '{p2['name']}' — {p2['rows']:,} rows × {p2['cols']} cols")
        except Exception as e:
            st.error(str(e))

    df2 = st.session_state.compare_df
    p2  = st.session_state.compare_profile

    if df2 is None:
        st.markdown('<div class="drag-zone">👆 Upload a second dataset above — or try loading the sample as a comparison</div>', unsafe_allow_html=True)
        if st.button("Load sample as comparison", key="comp_sample"):
            df2, p2 = load_file(SAMPLE_PATH, "comparison_sample")
            st.session_state.compare_df = df2
            st.session_state.compare_profile = p2
            st.rerun()
    else:
        # Side-by-side KPIs
        st.markdown("#### Dataset Comparison")
        c1h, c2h = st.columns(2)
        with c1h:
            st.markdown(f"**Dataset A:** `{p['name']}`")
            st.markdown(f'<div class="metric-card"><div class="metric-val">{p["rows"]:,}</div><div class="metric-lbl">Rows</div></div>', unsafe_allow_html=True)
        with c2h:
            st.markdown(f"**Dataset B:** `{p2['name']}`")
            st.markdown(f'<div class="metric-card"><div class="metric-val">{p2["rows"]:,}</div><div class="metric-lbl">Rows</div></div>', unsafe_allow_html=True)

        # Shared numeric columns
        shared_nc = [c for c in p["numeric_columns"] if c in p2["numeric_columns"]]
        if shared_nc:
            st.markdown("#### Distribution Comparison (shared numeric columns)")
            sel_col = st.selectbox("Column to compare", shared_nc, key="comp_col")
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Histogram(x=df[sel_col].dropna(), name=f"A: {p['name']}",
                                            opacity=0.7, marker_color="#6366f1"))
            fig_cmp.add_trace(go.Histogram(x=df2[sel_col].dropna(), name=f"B: {p2['name']}",
                                            opacity=0.7, marker_color="#ec4899"))
            fig_cmp.update_layout(barmode="overlay", title=f"Distribution comparison: {sel_col}",
                                   template="plotly_dark")
            from core.engine import _style_fig
            _style_fig(fig_cmp)
            st.plotly_chart(fig_cmp, use_container_width=True, key="cmp_chart")

            # Stats table comparison
            eda_a = auto_eda(df)
            eda_b = auto_eda(df2)
            rows_cmp = []
            for col in shared_nc:
                sa = eda_a["numeric"].get(col, {})
                sb = eda_b["numeric"].get(col, {})
                rows_cmp.append({
                    "Column": col,
                    "A Mean": f"{sa.get('mean',0):.3f}", "B Mean": f"{sb.get('mean',0):.3f}",
                    "A Std":  f"{sa.get('std',0):.3f}",  "B Std":  f"{sb.get('std',0):.3f}",
                    "A Outliers%": f"{sa.get('outlier_pct',0):.1f}%",
                    "B Outliers%": f"{sb.get('outlier_pct',0):.1f}%",
                })
            st.dataframe(pd.DataFrame(rows_cmp), use_container_width=True)
        else:
            st.info("No shared numeric columns found between the two datasets.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 — REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_report:
    st.markdown("### 📄 Export & Report")

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("#### 📑 PDF Analytics Report")
        st.markdown('<div class="dz-card">Generates a professional multi-page PDF with:<br>• Dataset overview & quality score<br>• Key insights & outlier flags<br>• Numeric summary table<br>• Correlation analysis<br>• Top segment bar chart<br>• Auto-generated data story</div>', unsafe_allow_html=True)
        if st.button("🎯 Generate PDF Report", use_container_width=True, key="gen_pdf"):
            with st.spinner("Building report..."):
                try:
                    path = generate_pdf_report(df, p, out_dir="/tmp/datazen_reports")
                    with open(path, "rb") as f:
                        st.download_button("⬇️ Download PDF", f.read(),
                                           file_name=os.path.basename(path),
                                           mime="application/pdf",
                                           use_container_width=True)
                    st.success("Report ready!")
                except Exception as e:
                    st.error(f"Report error: {e}\n{traceback.format_exc()}")

    with r2:
        st.markdown("#### 📖 Data Story")
        if st.button("✍️ Generate Story", use_container_width=True, key="gen_story"):
            with st.spinner("Writing narrative..."):
                story = generate_story(df, p)
                st.session_state["_story"] = story
        if st.session_state.get("_story"):
            st.markdown(st.session_state["_story"])

    st.markdown("---")
    st.markdown("#### ⬇️ Export Dataset")
    e1, e2, e3 = st.columns(3)
    with e1:
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button("📄 Export as CSV", csv_bytes, "datazen_export.csv", "text/csv",
                            use_container_width=True)
    with e2:
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        st.download_button("📊 Export as Excel", buf.getvalue(), "datazen_export.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True)
    with e3:
        json_bytes = df.to_json(orient="records", indent=2).encode()
        st.download_button("🔡 Export as JSON", json_bytes, "datazen_export.json",
                            "application/json", use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📊 Save Current Chart")
    if st.session_state.viz_history:
        latest = st.session_state.viz_history[-1]
        import plotly.io as pio
        try:
            img_bytes = pio.to_image(latest["fig"], format="png", scale=2, width=1200, height=700)
            st.download_button("🖼 Download last chart (PNG)", img_bytes,
                                "datazen_chart.png", "image/png", use_container_width=True)
        except:
            chart_json = pio.to_json(latest["fig"]).encode()
            st.download_button("📦 Download last chart (JSON)", chart_json,
                                "datazen_chart.json", "application/json", use_container_width=True)
    else:
        st.info("Build a chart in the Visual Builder first, then come back to export it.")
