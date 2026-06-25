"""
DataZen Core Engine v2.1 - PDF fix + better AI + ML predictions
"""
from __future__ import annotations
import io, os, re, difflib, warnings, traceback
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import duckdb
warnings.filterwarnings("ignore")

PALETTE = px.colors.qualitative.Bold
GRADIENT = ["#6366f1","#8b5cf6","#ec4899","#f59e0b","#10b981","#3b82f6","#ef4444","#14b8a6"]
SEQ_SCALE = "Viridis"
DIV_SCALE  = "RdYlGn"

_SUBS = {
    "\u2022":"-","\u2192":"->","\u2190":"<-","\u2194":"<->",
    "\u2191":"^","\u2193":"v","\u2018":"'","\u2019":"'",
    "\u201c":'"',"\u201d":'"',"\u2013":"-","\u2014":"--",
    "\u2026":"...","\u00b7":"-","\u2713":"OK","\u2714":"OK",
}
def _pdf_safe(t: str) -> str:
    for b,g in _SUBS.items(): t=t.replace(b,g)
    return t.encode("latin-1","replace").decode("latin-1")

SUPPORTED = {".csv",".xlsx",".xls",".tsv",".json",".parquet"}
def load_file(src, name="dataset"):
    if isinstance(src, str):
        ext=os.path.splitext(src)[1].lower(); buf=src
    else:
        ext=os.path.splitext(src.name)[1].lower(); buf=src
    R={".csv":lambda b:pd.read_csv(b),".tsv":lambda b:pd.read_csv(b,sep="\t"),
       ".xlsx":lambda b:pd.read_excel(b),".xls":lambda b:pd.read_excel(b),
       ".json":lambda b:pd.read_json(b),".parquet":lambda b:pd.read_parquet(b)}
    if ext not in R: raise ValueError(f"Unsupported: {ext}")
    df=R[ext](buf)
    df.columns=[str(c).strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype==object and any(k in col.lower() for k in ("date","time","day","month","year")):
            try:
                conv=pd.to_datetime(df[col],errors="coerce",format="mixed")
                if conv.notna().mean()>0.7: df[col]=conv
            except: pass
    df=df.dropna(how="all")
    for col in df.select_dtypes(include=np.number).columns:
        df[col]=df[col].fillna(df[col].median())
    return df, build_profile(df,name)

def build_profile(df, name="dataset"):
    nc=df.select_dtypes(include=np.number).columns.tolist()
    cc=df.select_dtypes(exclude=[np.number,"datetime64[ns]"]).columns.tolist()
    dtc=df.select_dtypes(include=["datetime64[ns]"]).columns.tolist()
    missing={c:int(df[c].isna().sum()) for c in df.columns}
    comp=1-df.isna().mean().mean(); uniq=1-(df.duplicated().sum()/max(len(df),1))
    quality=round((comp*0.6+uniq*0.4)*100,1)
    return {"name":name,"rows":len(df),"cols":df.shape[1],"columns":list(df.columns),
            "dtypes":{c:str(df[c].dtype) for c in df.columns},"missing":missing,
            "missing_total":sum(missing.values()),"numeric_columns":nc,
            "categorical_columns":cc,"datetime_columns":dtc,"quality_score":quality,
            "memory_mb":round(df.memory_usage(deep=True).sum()/1e6,2)}

CHART_TYPES=["Bar","Line","Scatter","Histogram","Pie","Heatmap","Box","Violin",
             "Area","Bubble","Treemap","Funnel","Sunburst","Density"]

def _style_fig(fig):
    fig.update_layout(
        paper_bgcolor="rgba(15,15,25,0.95)",plot_bgcolor="rgba(20,20,35,0.95)",
        font=dict(family="Inter,sans-serif",color="#e2e8f0"),
        title_font=dict(size=18,color="white",family="Inter"),
        legend=dict(bgcolor="rgba(255,255,255,0.05)",bordercolor="rgba(255,255,255,0.1)",borderwidth=1),
        margin=dict(l=40,r=40,t=55,b=40),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)",zerolinecolor="rgba(255,255,255,0.15)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)",zerolinecolor="rgba(255,255,255,0.15)"))

def build_chart(df,chart_type,x_col=None,y_col=None,color_col=None,size_col=None,agg_func="sum",title=None):
    t=chart_type.lower(); label=title or f"{chart_type}: {y_col or ''} by {x_col or ''}"
    try:
        if t=="bar" and x_col and y_col:
            g=df.groupby(x_col,as_index=False)[y_col].agg(agg_func).sort_values(y_col,ascending=False)
            fig=px.bar(g,x=x_col,y=y_col,color=x_col,title=label,color_discrete_sequence=GRADIENT,template="plotly_dark")
            fig.update_traces(texttemplate="%{y:.2s}",textposition="outside")
        elif t=="line" and x_col and y_col:
            fig=px.line(df.sort_values(x_col),x=x_col,y=y_col,color=color_col,title=label,color_discrete_sequence=GRADIENT,markers=True,template="plotly_dark")
        elif t=="scatter" and x_col and y_col:
            fig=px.scatter(df,x=x_col,y=y_col,color=color_col,size=size_col,title=label,template="plotly_dark",color_discrete_sequence=GRADIENT,opacity=0.75)
        elif t=="histogram" and x_col:
            fig=px.histogram(df,x=x_col,color=color_col,title=label,color_discrete_sequence=GRADIENT,marginal="box",template="plotly_dark",opacity=0.85)
        elif t=="pie" and x_col and y_col:
            g=df.groupby(x_col,as_index=False)[y_col].sum().sort_values(y_col,ascending=False).head(8)
            fig=px.pie(g,names=x_col,values=y_col,title=label,template="plotly_dark",color_discrete_sequence=GRADIENT,hole=0.35)
            fig.update_traces(textposition="inside",textinfo="percent+label",pull=[0.05]+[0]*(len(g)-1))
        elif t=="heatmap":
            corr=df.select_dtypes(include=np.number).corr()
            fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",title=label or "Correlation Heatmap",template="plotly_dark",aspect="auto")
        elif t=="box" and y_col:
            fig=px.box(df,x=x_col,y=y_col,color=x_col or color_col,title=label,color_discrete_sequence=GRADIENT,template="plotly_dark",notched=True,points="outliers")
        elif t=="violin" and y_col:
            fig=px.violin(df,x=x_col,y=y_col,color=x_col or color_col,title=label,color_discrete_sequence=GRADIENT,template="plotly_dark",box=True,points="all")
        elif t=="area" and x_col and y_col:
            fig=px.area(df.sort_values(x_col),x=x_col,y=y_col,color=color_col,title=label,color_discrete_sequence=GRADIENT,template="plotly_dark")
        elif t=="bubble" and x_col and y_col:
            fig=px.scatter(df,x=x_col,y=y_col,size=size_col or y_col,color=color_col,title=label,template="plotly_dark",color_discrete_sequence=GRADIENT,size_max=50,opacity=0.8)
        elif t=="treemap" and x_col and y_col:
            g=df.groupby(x_col,as_index=False)[y_col].sum()
            fig=px.treemap(g,path=[x_col],values=y_col,title=label,color=y_col,color_continuous_scale=SEQ_SCALE,template="plotly_dark")
        elif t=="funnel" and x_col and y_col:
            g=df.groupby(x_col,as_index=False)[y_col].sum().sort_values(y_col,ascending=False)
            fig=px.funnel(g,x=y_col,y=x_col,title=label,color_discrete_sequence=GRADIENT,template="plotly_dark")
        elif t=="sunburst" and x_col and y_col:
            try:
                cat_c=df.select_dtypes(exclude=np.number).columns.tolist()
                path=[x_col]+([color_col] if color_col and color_col in cat_c else [])
                fig=px.sunburst(df,path=path,values=y_col if y_col in df.select_dtypes(include=np.number).columns else None,title=label,color_discrete_sequence=GRADIENT,template="plotly_dark")
            except:
                g=df.groupby(x_col,as_index=False)[y_col].sum()
                fig=px.pie(g,names=x_col,values=y_col,title=label,template="plotly_dark",color_discrete_sequence=GRADIENT)
        elif t=="density" and x_col and y_col:
            fig=px.density_heatmap(df,x=x_col,y=y_col,title=label,color_continuous_scale=SEQ_SCALE,template="plotly_dark",marginal_x="histogram",marginal_y="histogram")
        else:
            fig=go.Figure(); fig.add_annotation(text=f"Select X and Y columns for a {chart_type} chart",xref="paper",yref="paper",x=0.5,y=0.5,showarrow=False,font=dict(size=18,color="white")); fig.update_layout(template="plotly_dark",title=label)
    except Exception as e:
        fig=go.Figure(); fig.add_annotation(text=f"Chart error: {e}",xref="paper",yref="paper",x=0.5,y=0.5,showarrow=False,font=dict(size=14,color="#f87171")); fig.update_layout(template="plotly_dark",title=label)
    _style_fig(fig); return fig

def auto_eda(df):
    nc=df.select_dtypes(include=np.number).columns.tolist()
    cc=df.select_dtypes(exclude=[np.number,"datetime64[ns]"]).columns.tolist()
    dtc=df.select_dtypes(include=["datetime64[ns]"]).columns.tolist()
    stats={}
    for c in nc:
        s=df[c].dropna(); q1,q3=s.quantile(0.25),s.quantile(0.75); iqr=q3-q1
        out=s[(s<q1-1.5*iqr)|(s>q3+1.5*iqr)]
        stats[c]={"mean":round(float(s.mean()),3),"median":round(float(s.median()),3),
                  "std":round(float(s.std()),3) if len(s)>1 else 0,"min":round(float(s.min()),3),
                  "max":round(float(s.max()),3),"skew":round(float(s.skew()),3),
                  "outliers":int(len(out)),"outlier_pct":round(len(out)/len(s)*100,1) if len(s) else 0}
    cat_s={}
    for c in cc:
        s=df[c].dropna(); vc=s.value_counts().head(6)
        cat_s[c]={"unique":int(s.nunique()),"top":{str(k):int(v) for k,v in vc.items()}}
    pairs=[]
    if len(nc)>=2:
        corr=df[nc].corr()
        for i in range(len(nc)):
            for j in range(i+1,len(nc)):
                v=corr.iloc[i,j]
                if pd.notna(v): pairs.append({"a":nc[i],"b":nc[j],"r":round(float(v),3)})
        pairs.sort(key=lambda x:abs(x["r"]),reverse=True)
    return {"numeric":stats,"categorical":cat_s,"correlations":pairs[:8],"numeric_cols":nc,"cat_cols":cc,"dt_cols":dtc}

def eda_charts(df):
    eda=auto_eda(df); nc=eda["numeric_cols"][:4]; cc=eda["cat_cols"][:2]; dtc=eda["dt_cols"]; figs=[]
    if nc:
        n=len(nc); rn=(n+1)//2
        fig=make_subplots(rows=rn,cols=2,subplot_titles=[f"Distribution: {c}" for c in nc])
        for i,c in enumerate(nc):
            fig.add_trace(go.Histogram(x=df[c],marker_color=GRADIENT[i],name=c,showlegend=False,opacity=0.85),row=i//2+1,col=i%2+1)
        fig.update_layout(title="Numeric Distributions",template="plotly_dark",paper_bgcolor="rgba(15,15,25,0.95)",plot_bgcolor="rgba(20,20,35,0.95)",font=dict(color="#e2e8f0"),height=350*rn)
        figs.append(("Distributions",fig))
    if len(nc)>=2:
        corr=df[nc[:8]].select_dtypes(include=np.number).corr()
        fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",title="Correlation Heatmap",template="plotly_dark",aspect="auto"); _style_fig(fig); figs.append(("Correlations",fig))
    for c in cc:
        vc2=df[c].value_counts().head(8)
        fig=px.bar(x=vc2.index.astype(str),y=vc2.values,title=f"{c} Breakdown",color=vc2.index.astype(str),color_discrete_sequence=GRADIENT,template="plotly_dark",labels={"x":c,"y":"count"}); _style_fig(fig); figs.append((f"{c} Breakdown",fig))
    if dtc and nc:
        dc2,vc3=dtc[0],nc[0]; tmp=df[[dc2,vc3]].dropna().sort_values(dc2)
        m=tmp.set_index(dc2)[vc3].resample("ME").sum().reset_index()
        fig=px.area(m,x=dc2,y=vc3,title=f"{vc3} Over Time",color_discrete_sequence=["#6366f1"],template="plotly_dark")
        fig.update_traces(fill="tozeroy",fillcolor="rgba(99,102,241,0.2)",line=dict(color="#6366f1",width=2)); _style_fig(fig); figs.append(("Time Trend",fig))
    return figs

_MODEL_CACHE: Dict = {}

def train_predictor(df, target_col):
    from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, accuracy_score
    feat=df.drop(columns=[target_col]).copy(); y_raw=df[target_col].copy()
    encoders={}
    for col in feat.select_dtypes(include="object").columns:
        le=LabelEncoder(); feat[col]=le.fit_transform(feat[col].astype(str)); encoders[col]=le
    for col in feat.select_dtypes(include=["datetime64[ns]"]).columns:
        feat[col]=feat[col].astype(np.int64)//10**9
    feat=feat.select_dtypes(include=np.number).fillna(0); feature_names=feat.columns.tolist(); X=feat.values
    is_clf=(y_raw.nunique()<=10 and y_raw.dtype==object) or (y_raw.nunique()<=5 and pd.api.types.is_integer_dtype(y_raw))
    if is_clf:
        le_y=LabelEncoder(); y=le_y.fit_transform(y_raw.astype(str)); model=GradientBoostingClassifier(n_estimators=80,random_state=42); ttype="classifier"
    else:
        y=pd.to_numeric(y_raw,errors="coerce").fillna(0).values; le_y=None; model=GradientBoostingRegressor(n_estimators=80,random_state=42); ttype="regressor"
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42); model.fit(Xtr,ytr)
    if ttype=="regressor": score=round(r2_score(yte,model.predict(Xte)),3); slbl="R2"
    else: score=round(accuracy_score(yte,model.predict(Xte)),3); slbl="Accuracy"
    imps=sorted(zip(feature_names,model.feature_importances_),key=lambda x:x[1],reverse=True)
    return {"model":model,"feature_names":feature_names,"encoders":encoders,"le_y":le_y,"target_type":ttype,"target_col":target_col,"score":score,"score_label":slbl,"importances":imps[:8]}

def predict_from_input(mi, input_values):
    row=[]
    for f in mi["feature_names"]:
        val=input_values.get(f,0)
        if f in mi["encoders"]:
            try: val=mi["encoders"][f].transform([str(val)])[0]
            except: val=0
        try: row.append(float(val))
        except: row.append(0.0)
    pred=mi["model"].predict(np.array([row]))[0]
    if mi["target_type"]=="classifier" and mi["le_y"] is not None:
        return f"Predicted {mi['target_col']}: {mi['le_y'].inverse_transform([int(pred)])[0]}"
    return f"Predicted {mi['target_col']}: {pred:,.2f}"

def extract_prediction_request(question, df, profile):
    q=question.lower()
    triggers=["what would","what could","what is the","what will","predict","estimate",
              "if i have","if there are","calculate the","how much would","probable",
              "expected price","expected value","if i need","if there is","if the"]
    if not any(t in q for t in triggers): return None
    nc=profile["numeric_columns"]; cc=profile["categorical_columns"]
    target=None
    # First: check for "predict X if" / "what would X be" patterns
    explicit = re.search(r"(?:predict|forecast|estimate|what would|what will|what could)\s+([a-z_\s]+?)\s+(?:if|when|be|for)", q)
    if explicit:
        noun = explicit.group(1).strip()
        for col in nc:
            if col.lower() in noun or col.lower().replace("_"," ") in noun:
                target=col; break
    # Fallback: scan for any col name in question
    if target is None:
        for col in reversed(nc):
            cl=col.lower(); cl_sp=cl.replace("_"," ")
            if cl in q or cl_sp in q: target=col; break
    if target is None and nc: target=nc[-1]
    feature_values={}
    for col in [c for c in nc+cc if c!=target]:
        cl=col.lower(); cl_sp=cl.replace("_"," ")
        first=cl_sp.split()[0]
        # patterns for both underscore and space forms
        patterns=[
            rf"(\d+[\.,]?\d*)\s+{re.escape(cl_sp)}",        # "10 unit price"
            rf"{re.escape(cl_sp)}\s*[=:]\s*(\d+[\.,]?\d*)", # "unit price=10"
            rf"{re.escape(cl_sp)}\s+(\d+[\.,]?\d*)",          # "unit price 10"
            rf"(\d+[\.,]?\d*)\s+{re.escape(cl)}",             # "10 unit_price"
            rf"{re.escape(cl)}\s*[=:]\s*(\d+[\.,]?\d*)",     # "unit_price=10"
        ]
        if len(first)>=4:
            patterns+=[
                rf"(\d+[\.,]?\d*)\s+{re.escape(first)}",
                rf"{re.escape(first)}\s*[=:]\s*(\d+[\.,]?\d*)"
            ]
        for pat in patterns:
            m=re.search(pat,q.replace(",",""))
            if m: feature_values[col]=float(m.group(1)); break
    return {"target":target,"feature_values":feature_values} if feature_values else None

INTENTS={
    "ranking":["top","highest","lowest","best","worst","rank","leading","bottom","most","least"],
    "trend":["trend","over time","growth","monthly","yearly","daily","history","timeline","by month","by year"],
    "comparison":["compare","vs","versus","between","difference","which is better"],
    "correlation":["correlation","relationship","affect","impact","related","influence","drive","factor"],
    "distribution":["distribution","spread","histogram","range","how is","how are"],
    "composition":["share","percentage","proportion","breakdown","composition","makeup"],
    "change":["decline","declining","drop","decrease","increase","why did","fell","rose","changed"],
    "forecast":["forecast","predict","next month","next week","future","projection","next quarter"],
    "anomaly":["anomaly","outlier","fraud","unusual","abnormal","spike","suspicious","detect","detection"],
    "average":["average","mean","avg","typical","normally"],
    "count":["count","how many","number of","total records"],
    "describe":["describe","summary","overview","summarize","tell me about","what columns","what data"],
}
PRIORITY=["forecast","anomaly","correlation","change","ranking","composition","average","count","trend","distribution","comparison","describe"]

def _classify(q):
    q=q.lower(); scores={i:sum(1 for k in kws if k in q) for i,kws in INTENTS.items()}
    scores={k:v for k,v in scores.items() if v>0}
    if not scores: return "describe"
    best=max(scores.values()); tied=[i for i,s in scores.items() if s==best]
    for p in PRIORITY:
        if p in tied: return p
    return tied[0]

def _match_cols(q, cols):
    q=q.lower(); matched=[]
    for c in cols:
        cl=c.lower().replace("_"," ")
        if cl in q or c.lower() in q: matched.append(c)
        elif difflib.get_close_matches(cl,q.split(),n=1,cutoff=0.82): matched.append(c)
    return list(dict.fromkeys(matched))

def ask(question, df, profile):
    nc=profile["numeric_columns"]; cc=profile["categorical_columns"]; dtc=profile["datetime_columns"]
    pred_req=extract_prediction_request(question,df,profile)
    if pred_req: return _handle_prediction(pred_req,df,profile,question)
    intent=_classify(question); mentioned=_match_cols(question,list(df.columns))
    vc=next((c for c in mentioned if c in nc),nc[0] if nc else None)
    gc=next((c for c in mentioned if c in cc),cc[0] if cc else None)
    dtc2=next((c for c in mentioned if c in dtc),dtc[0] if dtc else None)
    nm=re.search(r"top\s+(\d+)",question.lower()); n=int(nm.group(1)) if nm else 10
    agg="mean" if any(k in question.lower() for k in ("average","avg","mean")) else "sum"
    fig=None; table=None; answer=""
    try:
        if intent=="ranking" and gc and vc:
            g=df.groupby(gc,as_index=False)[vc].agg(agg).sort_values(vc,ascending=False).head(n)
            fig=build_chart(df,"bar",gc,vc,agg_func=agg,title=f"Top {n} {gc} by {agg}({vc})"); table=g.reset_index(drop=True)
            top=g.iloc[0]; answer=(f"**Top {n} {gc} by {agg} of {vc}:**\n\n- **Leader:** '{top[gc]}' with **{top[vc]:,.2f}**\n"
                                   +(f"- 2nd: '{g.iloc[1][gc]}' ({g.iloc[1][vc]:,.2f})\n" if len(g)>1 else "")
                                   +f"- Total across all: {df[vc].agg(agg):,.2f}")
        elif intent=="average" and vc:
            if gc:
                g=df.groupby(gc,as_index=False)[vc].mean().sort_values(vc,ascending=False)
                fig=build_chart(df,"bar",gc,vc,agg_func="mean",title=f"Average {vc} by {gc}"); table=g.reset_index(drop=True)
                answer=f"**Average {vc} by {gc}:**\n\n- Highest: **'{g.iloc[0][gc]}'** (avg {g.iloc[0][vc]:,.2f})\n- Overall mean: **{df[vc].mean():,.2f}**\n- Std deviation: {df[vc].std():,.2f}"
            else:
                fig=build_chart(df,"histogram",vc,title=f"Distribution of {vc}")
                answer=f"**Average {vc}: {df[vc].mean():,.2f}**\n\n- Median: {df[vc].median():,.2f}\n- Std: {df[vc].std():,.2f}\n- Range: {df[vc].min():,.2f} to {df[vc].max():,.2f}"
        elif intent=="count":
            if gc:
                g=df.groupby(gc).size().reset_index(name="count").sort_values("count",ascending=False)
                fig=build_chart(g,"bar",gc,"count",title=f"Count by {gc}"); table=g
                answer=f"**Count by {gc}:**\n\n- Most common: **'{g.iloc[0][gc]}'** ({g.iloc[0]['count']:,})\n- Total records: **{len(df):,}**\n- Unique values: {df[gc].nunique()}"
            else: answer=f"**Total records: {len(df):,}** | Columns: {df.shape[1]}"
        elif intent=="trend" and dtc2 and vc:
            tmp=df[[dtc2,vc]].dropna().sort_values(dtc2); monthly=tmp.set_index(dtc2)[vc].resample("ME").sum().reset_index()
            fig=px.area(monthly,x=dtc2,y=vc,title=f"{vc} trend over time",color_discrete_sequence=["#6366f1"],template="plotly_dark")
            fig.update_traces(fill="tozeroy",fillcolor="rgba(99,102,241,0.2)"); _style_fig(fig); table=monthly
            if len(monthly)>=2 and monthly[vc].iloc[0]!=0:
                pct=(monthly[vc].iloc[-1]-monthly[vc].iloc[0])/abs(monthly[vc].iloc[0])*100
                peak=monthly.loc[monthly[vc].idxmax()]
                answer=f"**{vc} over time:**\n\n- Overall change: **{'up' if pct>=0 else 'down'} {abs(pct):.1f}%**\n- Peak: **{str(peak[dtc2])[:7]}** ({peak[vc]:,.2f})\n- Latest: {monthly[vc].iloc[-1]:,.2f}"
            else: answer=f"Showing {vc} trend — {len(monthly)} periods."
        elif intent=="correlation":
            cols_m=[c for c in mentioned if c in nc]; x,y=(cols_m[0],cols_m[1]) if len(cols_m)>=2 else (nc[0],nc[1]) if len(nc)>=2 else (None,None)
            if x and y:
                r=df[[x,y]].dropna().corr().iloc[0,1]; fig=build_chart(df,"scatter",x,y,title=f"{x} vs {y} (r={r:.2f})")
                strength="strong" if abs(r)>0.6 else "moderate" if abs(r)>0.3 else "weak"; direction="positive" if r>0 else "negative"
                answer=f"**Correlation: {x} vs {y}**\n\n- Pearson r = **{r:.3f}** ({strength} {direction})\n- {'Both tend to rise together.' if r>0 else 'One rises as the other falls.'}\n- {'Meaningful relationship worth investigating.' if abs(r)>0.4 else 'Weak relationship.'}"
            else:
                fig=build_chart(df,"heatmap",title="Full Correlation Matrix")
                answer="Full correlation matrix — darker red = stronger positive, darker blue = stronger negative."
        elif intent=="distribution" and vc:
            fig=build_chart(df,"histogram",vc,title=f"Distribution of {vc}"); s=df[vc].dropna()
            sk="right-skewed" if s.skew()>1 else "left-skewed" if s.skew()<-1 else "roughly symmetric"
            answer=f"**Distribution of {vc}:**\n\n- Mean: **{s.mean():,.2f}** | Median: **{s.median():,.2f}**\n- Std: {s.std():,.2f} | Range: {s.min():,.2f} to {s.max():,.2f}\n- Shape: **{sk}**"
        elif intent=="composition" and gc and vc:
            fig=build_chart(df,"pie",gc,vc,title=f"{vc} breakdown by {gc}")
            g=df.groupby(gc)[vc].sum().sort_values(ascending=False); total=g.sum()
            answer=f"**{vc} by {gc}:**\n\n"+"\n".join([f"- **'{k}'**: {v:,.2f} ({v/total*100:.1f}%)" for k,v in g.head(5).items()])+f"\n- Total: **{total:,.2f}**"
        elif intent in ("change","comparison") and dtc2 and vc:
            tmp=df[[dtc2,vc]].dropna().sort_values(dtc2); monthly=tmp.set_index(dtc2)[vc].resample("ME").sum()
            if len(monthly)>=2:
                cur,prior=monthly.iloc[-1],monthly.iloc[-2]; pct=(cur-prior)/abs(prior)*100 if prior else 0
                fig=px.bar(monthly.reset_index(),x=dtc2,y=vc,title=f"{vc} month-over-month",color=vc,color_continuous_scale=DIV_SCALE,template="plotly_dark"); _style_fig(fig)
                answer=f"**{vc} change:**\n\n- Latest: **{cur:,.2f}** vs prior **{prior:,.2f}**\n- Change: **{'up' if pct>=0 else 'down'} {abs(pct):.1f}%**\n- Peak: {monthly.max():,.2f}"
            else: answer="Not enough periods to compare."
        elif intent=="forecast":
            answer="Use the **Forecast tab** to generate a time-series forecast with confidence bands."
        elif intent=="anomaly" and vc:
            from sklearn.ensemble import IsolationForest
            data=df[[vc]].dropna(); preds=IsolationForest(contamination=0.05,random_state=42).fit_predict(data)
            anom=data.copy(); anom["_a"]=preds==-1; n_a=int(anom["_a"].sum())
            xax=df.loc[anom.index,dtc2] if dtc2 else anom.index
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=xax[~anom["_a"].values],y=anom[vc][~anom["_a"].values],mode="markers",name="Normal",marker=dict(color="#6366f1",size=5,opacity=0.6)))
            fig.add_trace(go.Scatter(x=xax[anom["_a"].values],y=anom[vc][anom["_a"].values],mode="markers",name="Anomaly",marker=dict(color="#ef4444",size=12,symbol="x")))
            fig.update_layout(title=f"Anomaly Detection: {vc}",template="plotly_dark"); _style_fig(fig)
            answer=f"**Anomaly detection: {vc}**\n\n- Found **{n_a} anomalies** ({n_a/len(data)*100:.1f}%)\n- Normal range (5th-95th pct): {df[vc].quantile(0.05):,.2f} to {df[vc].quantile(0.95):,.2f}"
        else:
            eda2=auto_eda(df); tc=eda2["correlations"][0] if eda2["correlations"] else None
            answer=(f"**Dataset: {profile['name']}**\n\n- **{profile['rows']:,} rows x {profile['cols']} cols** | Quality: {profile['quality_score']}%\n"
                    +f"- Numeric: {', '.join(nc[:5])}\n- Categorical: {', '.join(cc[:4])}\n"
                    +(f"- Strongest correlation: **{tc['a']}** <-> **{tc['b']}** (r={tc['r']:.2f})\n" if tc else "")
                    +f"\nTry: 'top 5 {cc[0] if cc else 'groups'} by {nc[0] if nc else 'value'}', 'show {nc[0] if nc else 'metric'} trend', or 'predict {nc[-1] if nc else 'value'}'.")
    except Exception as e:
        answer=f"Analysis error: {e}. Try rephrasing or mention a column name directly."
    return {"intent":intent,"answer":answer,"chart":fig,"table":table}

def _handle_prediction(pred_req, df, profile, question):
    target=pred_req["target"]; fv=pred_req["feature_values"]
    try:
        ck=f"{id(df)}_{target}"
        if ck not in _MODEL_CACHE: _MODEL_CACHE[ck]=train_predictor(df,target)
        mi=_MODEL_CACHE[ck]; pred_text=predict_from_input(mi,fv)
        imp_df=pd.DataFrame(mi["importances"],columns=["Feature","Importance"])
        fig=px.bar(imp_df,x="Importance",y="Feature",orientation="h",title=f"Feature importance for predicting {target}",color="Importance",color_continuous_scale=SEQ_SCALE,template="plotly_dark"); _style_fig(fig)
        feat_lines="\n".join([f"  - {k}: **{v:,.2f}**" for k,v in fv.items()])
        missing=[f for f in mi["feature_names"] if f not in fv]
        answer=(f"**ML Prediction for {target}**\n\n"
                f"Your inputs:\n{feat_lines}\n\n**{pred_text}**\n\n"
                f"Model: Gradient Boosting | {mi['score_label']}: **{mi['score']:.3f}** (trained on {len(df):,} rows)\n"
                +(f"\n*{len(missing)} features used dataset averages: {', '.join(missing[:4])}*" if missing else ""))
    except Exception as e:
        fig=None; answer=f"Prediction error: {e}"
    return {"intent":"prediction","answer":answer,"chart":fig,"table":None}

def smart_recommendations(df, profile):
    eda=auto_eda(df); nc=profile["numeric_columns"]; cc=profile["categorical_columns"]; dtc=profile["datetime_columns"]; recs=[]
    for pair in eda["correlations"][:3]:
        if abs(pair["r"])>0.5: recs.append({"type":"Correlation","title":f"Strong link: {pair['a']} + {pair['b']}","desc":f"r={pair['r']:.2f} scatter plot recommended.","action":("scatter",pair["a"],pair["b"])})
    for c,s in eda["numeric"].items():
        if s["outlier_pct"]>5: recs.append({"type":"Outliers","title":f"High outliers in '{c}' ({s['outlier_pct']}%)","desc":f"{s['outliers']} outliers — box plot.","action":("box",None,c)})
    for c,s in eda["categorical"].items():
        if s["unique"]<=12 and nc: recs.append({"type":"Compare","title":f"Compare {nc[0]} by {c}","desc":f"'{c}' has {s['unique']} categories.","action":("bar",c,nc[0])})
    if dtc and nc: recs.append({"type":"Trend","title":f"Explore {nc[0]} over time","desc":"Area/Line chart shows growth patterns.","action":("area",dtc[0],nc[0])})
    return recs[:6]

def generate_insights(df, profile):
    eda=auto_eda(df); insights=[]
    for c,s in eda["numeric"].items():
        if s["outlier_pct"]>5: insights.append({"icon":"!","category":"Data Quality","severity":"warning","text":f"**{c}** has {s['outlier_pct']}% outliers."})
        if abs(s.get("skew",0))>1.5: d="right" if s["skew"]>0 else "left"; insights.append({"icon":"~","category":"Distribution","severity":"info","text":f"**{c}** is {d}-skewed (skew={s['skew']:.2f})."})
    for pair in eda["correlations"][:3]:
        if abs(pair["r"])>0.5:
            sign="positively" if pair["r"]>0 else "negatively"
            insights.append({"icon":"~","category":"Correlation","severity":"info","text":f"**{pair['a']}** and **{pair['b']}** are strongly {sign} correlated (r={pair['r']:.2f})."})
    for c,s in eda["categorical"].items():
        top=list(s["top"].items())
        if top: k,v=top[0]; total=sum(s["top"].values()); insights.append({"icon":"*","category":"Composition","severity":"info","text":f"**'{k}'** dominates **{c}** at {v/total*100:.1f}%."})
    if profile["missing_total"]>0: insights.append({"icon":"?","category":"Missing Data","severity":"warning","text":f"**{profile['missing_total']:,} missing values** across {sum(1 for v in profile['missing'].values() if v>0)} columns."})
    nc=profile["numeric_columns"]; dtc=profile["datetime_columns"]
    if dtc and nc:
        try:
            tmp=df[[dtc[0],nc[0]]].dropna().sort_values(dtc[0]); monthly=tmp.set_index(dtc[0])[nc[0]].resample("ME").sum()
            if len(monthly)>=2 and monthly.iloc[0]!=0:
                pct=(monthly.iloc[-1]-monthly.iloc[0])/abs(monthly.iloc[0])*100
                insights.append({"icon":"^" if pct>=0 else "v","category":"Trend","severity":"success" if pct>=0 else "warning","text":f"**{nc[0]}** has {'grown' if pct>=0 else 'declined'} by **{abs(pct):.1f}%** over the period."})
        except: pass
    insights.append({"icon":"i","category":"Dataset","severity":"info","text":f"**{profile['rows']:,} rows x {profile['cols']} cols** | Quality: **{profile['quality_score']}%** | Size: **{profile['memory_mb']} MB**"})
    return insights[:10]

def forecast(df, date_col, value_col, periods=30, freq="D"):
    tmp=df[[date_col,value_col]].dropna().copy(); tmp[date_col]=pd.to_datetime(tmp[date_col])
    series=tmp.groupby(date_col)[value_col].sum().sort_index().asfreq(freq).interpolate(limit_direction="both")
    method="holt_winters"
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        if len(series)<10: raise ValueError("too short")
        sp=7 if freq=="D" and len(series)>=14 else None
        model=ExponentialSmoothing(series,trend="add",seasonal="add" if sp else None,seasonal_periods=sp,initialization_method="estimated").fit(optimized=True)
        fc_vals=model.forecast(periods); resid_std=np.std(model.resid) if hasattr(model,"resid") else series.std()
    except:
        method="linear_trend"
        from sklearn.linear_model import LinearRegression
        y=series.values; X=np.arange(len(y)).reshape(-1,1); lr=LinearRegression().fit(X,y)
        fi=pd.date_range(series.index[-1],periods=periods+1,freq=freq)[1:]; fc_vals=pd.Series(lr.predict(np.arange(len(y),len(y)+periods).reshape(-1,1)),index=fi)
        resid_std=series.diff().std() or series.std()
    lower=fc_vals-1.96*resid_std; upper=fc_vals+1.96*resid_std
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=series.index,y=series.values,mode="lines",name="Historical",line=dict(color="#6366f1",width=2)))
    fig.add_trace(go.Scatter(x=fc_vals.index,y=fc_vals.values,mode="lines",name="Forecast",line=dict(color="#10b981",width=2,dash="dash")))
    fig.add_trace(go.Scatter(x=list(fc_vals.index)+list(fc_vals.index[::-1]),y=list(upper.values)+list(lower.values[::-1]),fill="toself",fillcolor="rgba(16,185,129,0.15)",line=dict(color="rgba(0,0,0,0)"),name="95% CI"))
    fig.update_layout(title=f"{value_col} Forecast - {periods} periods ({method})",template="plotly_dark"); _style_fig(fig)
    last=series.iloc[-1]; last_fc=fc_vals.iloc[-1]; pct=(last_fc-last)/abs(last)*100 if last else 0
    summary=f"**{value_col}** projected to **{'grow' if pct>=0 else 'decline'} {abs(pct):.1f}%** over next {periods} periods ({method.replace('_',' ')})."
    fc_df=pd.DataFrame({date_col:fc_vals.index,f"{value_col}_forecast":fc_vals.values,"lower_bound":lower.values,"upper_bound":upper.values})
    return {"chart":fig,"summary":summary,"method":method,"forecast_df":fc_df,"series":series}

_BLOCKED=["DROP","DELETE","UPDATE","INSERT","ALTER","ATTACH","DETACH","COPY","PRAGMA","CREATE","REPLACE","TRUNCATE","GRANT","REVOKE","EXPORT","IMPORT","INSTALL","LOAD"]
def run_sql(df, query):
    q=query.strip().rstrip(";")
    if q.split(None,1)[0].upper() not in ("SELECT","WITH"): raise ValueError("Only SELECT/WITH allowed.")
    if ";" in q: raise ValueError("Multiple statements not allowed.")
    for kw in _BLOCKED:
        if re.search(rf"\b{kw}\b",q.upper()): raise ValueError(f"'{kw}' not allowed.")
    con=duckdb.connect(":memory:")
    try: con.register("data",df); return con.execute(query).fetchdf()
    finally: con.close()

def generate_story(df, profile):
    eda=auto_eda(df); nc=profile["numeric_columns"]; cc=profile["categorical_columns"]; dtc=profile["datetime_columns"]; parts=[]
    parts.append(f"## Data Story: {profile['name']}\n")
    parts.append(f"At a glance: {profile['rows']:,} records across {profile['cols']} dimensions. Quality score: {profile['quality_score']}%.\n")
    if nc:
        s=eda["numeric"].get(nc[0],{})
        if s: parts.append(f"Key metric - {nc[0]}: Average is {s['mean']:,.2f} (range: {s['min']:,.2f} to {s['max']:,.2f}). {'High variability.' if s['std']>s['mean']*0.5 else 'Stable.'}\n")
    if cc and nc:
        try:
            best=df.groupby(cc[0])[nc[0]].sum().sort_values(ascending=False)
            parts.append(f"Top performer: '{best.index[0]}' leads {cc[0]} in {nc[0]} ({best.iloc[0]:,.2f} = {best.iloc[0]/best.sum()*100:.1f}% of total).\n")
        except: pass
    for pair in eda["correlations"][:1]:
        if abs(pair["r"])>0.4: parts.append(f"Key driver: {pair['a']} and {pair['b']} move together (r={pair['r']:.2f}).\n")
    if dtc and nc:
        try:
            tmp=df[[dtc[0],nc[0]]].dropna().sort_values(dtc[0]); monthly=tmp.set_index(dtc[0])[nc[0]].resample("ME").sum()
            if len(monthly)>=2 and monthly.iloc[0]!=0:
                pct=(monthly.iloc[-1]-monthly.iloc[0])/abs(monthly.iloc[0])*100
                parts.append(f"Trend: {nc[0]} has {'grown' if pct>=0 else 'declined'} by {abs(pct):.1f}% from start to end.\n")
        except: pass
    parts.append("\nGenerated automatically by DataZen analytics engine.")
    return "\n".join(parts)

def generate_pdf_report(df, profile, out_dir="/tmp/datazen_reports"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fpdf import FPDF
    from datetime import datetime

    class PDF(FPDF):
        def header(self):
            self.set_fill_color(15,15,40); self.rect(0,0,210,28,"F")
            self.set_text_color(139,92,246); self.set_font("Helvetica","B",20); self.set_xy(10,7)
            self.cell(0,10,"DataZen Analytics Report")
            self.set_text_color(180,180,220); self.set_font("Helvetica","",9); self.set_xy(10,18)
            self.cell(0,6,_pdf_safe(f"Generated {datetime.now().strftime('%B %d, %Y at %H:%M')} | Dataset: {profile['name']}"))
            self.set_y(32); self.set_text_color(0,0,0)
        def footer(self):
            self.set_y(-15); self.set_font("Helvetica","I",8); self.set_text_color(120,120,140)
            self.cell(0,10,f"DataZen v2.1  |  Page {self.page_no()}",align="C")
        def section(self,title):
            self.ln(4); self.set_font("Helvetica","B",13); self.set_text_color(99,102,241)
            self.cell(0,8,_pdf_safe(title),new_x="LMARGIN",new_y="NEXT")
            self.set_draw_color(99,102,241); self.set_line_width(0.5); y=self.get_y(); self.line(10,y,200,y); self.ln(2); self.set_text_color(30,30,30)
        def bullet(self,text):
            self.set_font("Helvetica","",10); self.set_x(13)
            self.multi_cell(185,5.5,_pdf_safe("- "+text))

    pdf=PDF(); pdf.add_page()
    pdf.section("1. Dataset Overview"); pdf.set_font("Helvetica","",10)
    pdf.multi_cell(0,6,_pdf_safe(f"Name: {profile['name']}  |  Rows: {profile['rows']:,}  |  Cols: {profile['cols']}\nQuality: {profile['quality_score']}%  |  Missing: {profile['missing_total']:,}  |  Size: {profile['memory_mb']} MB"))
    ins_list=generate_insights(df,profile)
    pdf.section("2. Key Insights")
    for ins in ins_list[:7]: pdf.bullet(re.sub(r"\*\*?","",ins["text"]))
    eda=auto_eda(df); nc=profile["numeric_columns"]
    if nc:
        pdf.section("3. Numeric Summary"); pdf.set_font("Helvetica","B",8)
        hds=["Column","Mean","Median","Std","Min","Max","Outlier%"]; ws=[42,24,24,24,22,22,24]
        for h,w in zip(hds,ws): pdf.cell(w,6,h,border=1,align="C")
        pdf.ln(); pdf.set_font("Helvetica","",8)
        for col,s in eda["numeric"].items():
            for val,w in zip([col,f"{s['mean']:.2f}",f"{s['median']:.2f}",f"{s['std']:.2f}",f"{s['min']:.2f}",f"{s['max']:.2f}",f"{s['outlier_pct']:.1f}%"],ws):
                pdf.cell(w,6,_pdf_safe(str(val)),border=1,align="C")
            pdf.ln()
    if eda["correlations"]:
        pdf.section("4. Top Correlations")
        for p2 in eda["correlations"][:5]: pdf.bullet(f"{p2['a']} <-> {p2['b']} : r = {p2['r']:.3f}")
    cc=profile["categorical_columns"]
    if nc and cc:
        try:
            g=df.groupby(cc[0])[nc[0]].sum().sort_values(ascending=False).head(6)
            fig2,ax=plt.subplots(figsize=(7,3))
            ax.bar(g.index.astype(str),g.values,color=["#6366f1","#8b5cf6","#ec4899","#f59e0b","#10b981","#3b82f6"])
            ax.set_title(_pdf_safe(f"{nc[0]} by {cc[0]}"),fontsize=12); ax.tick_params(axis="x",rotation=30,labelsize=8); fig2.tight_layout()
            buf=io.BytesIO(); fig2.savefig(buf,format="png",dpi=130,bbox_inches="tight"); plt.close(fig2); buf.seek(0)
            pdf.section("5. Top Segment Chart"); pdf.image(buf,w=180)
        except: pass
    story=generate_story(df,profile); pdf.add_page(); pdf.section("6. Data Story"); pdf.set_font("Helvetica","",10)
    pdf.multi_cell(0,5.5,_pdf_safe(re.sub(r"\*\*?|\#{1,3}\s?","",story)))
    os.makedirs(out_dir,exist_ok=True); safe=re.sub(r"[^a-zA-Z0-9_-]","_",profile["name"])
    out_path=os.path.join(out_dir,f"{safe}_datazen_report.pdf"); pdf.output(out_path); return out_path
