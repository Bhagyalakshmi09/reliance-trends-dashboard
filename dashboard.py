
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")
 
# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reliance Trends – Fashion Analytics",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #e8d5f5; }
    .metric-card {
        background: linear-gradient(135deg, #1e1e3a 0%, #2a1a4a 100%);
        border: 1px solid #6c3fc7;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
    }
    .metric-val { font-size: 2rem; font-weight: 700; color: #c084fc; }
    .metric-label { font-size: 0.85rem; color: #a0a0c0; margin-top: 4px; }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #d8b4fe;
        border-left: 4px solid #7c3aed;
        padding-left: 10px;
        margin: 24px 0 12px 0;
    }
    div[data-testid="stSelectbox"] label,
    div[data-testid="stMultiSelect"] label,
    div[data-testid="stSlider"] label { color: #c4b5fd !important; }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e1e3a, #2a1a4a);
        border: 1px solid #6c3fc7;
        border-radius: 10px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)
 
PLOTLY_THEME = dict(
    paper_bgcolor="#0f0f1a",
    plot_bgcolor="#13132a",
    font=dict(color="#c4b5fd"),
    colorway=["#a855f7", "#ec4899", "#06b6d4", "#f59e0b", "#10b981", "#f43f5e", "#8b5cf6"],
)
 
# ── Data loader ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # Demo synthetic data matching the real schema
        np.random.seed(42)
        n = 800
        brands = ["Puma", "Adidas", "H&M", "Zara", "Levis", "Nike", "Arrow", "Van Heusen", "W", "Biba"]
        genders = ["Men", "Women", "Kids", "Unisex"]
        categories = ["Topwear", "Bottomwear", "Footwear", "Accessories", "Innerwear", "Ethnic Wear"]
        descriptions = [
            "cotton slim fit casual shirt", "round neck t-shirt polyester blend",
            "formal trousers regular fit", "floral printed kurta set women",
            "running shoes lightweight cushioned", "ethnic embroidered dupatta",
            "denim jeans stretch comfortable", "sports bra moisture wicking",
        ]
        orig = np.random.randint(300, 4000, n)
        disc_pct = np.random.uniform(0.05, 0.60, n)
        disc = (orig * (1 - disc_pct)).astype(int)
        df = pd.DataFrame({
            "Brand": np.random.choice(brands, n),
            "Description": np.random.choice(descriptions, n),
            "Original_Price (in Rs.)": orig,
            "Discount_Price (in Rs.)": disc,
            "Category_by_gender": np.random.choice(genders, n),
            "Category": np.random.choice(categories, n),
        })
    return df
 
@st.cache_data
def preprocess(df):
    df = df.copy()
    for col in ["Discount_Price (in Rs.)", "Original_Price (in Rs.)"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    df["Discount_Percentage"] = (
        (df["Original_Price (in Rs.)"] - df["Discount_Price (in Rs.)"]) /
        df["Original_Price (in Rs.)"] * 100
    ).round(2)
    df["Price_Difference"] = df["Original_Price (in Rs.)"] - df["Discount_Price (in Rs.)"]
    df = df.dropna(subset=["Original_Price (in Rs.)", "Discount_Price (in Rs.)"])
    return df
 
# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👗 Reliance Trends")
    st.markdown("### Fashion Analytics Dashboard")
    st.divider()
 
    uploaded = st.file_uploader("📂 Upload CSV", type=["csv"],
                                help="Upload 'Reliance Trends Fashion.csv'")
    st.divider()
 
    raw = load_data(uploaded)
    df = preprocess(raw)
 
    st.markdown("#### 🎛️ Filters")
    all_genders = sorted(df["Category_by_gender"].dropna().unique())
    sel_gender = st.multiselect("Gender", all_genders, default=all_genders)
 
    all_cats = sorted(df["Category"].dropna().unique())
    sel_cat = st.multiselect("Category", all_cats, default=all_cats)
 
    price_min, price_max = int(df["Discount_Price (in Rs.)"].min()), int(df["Discount_Price (in Rs.)"].max())
    price_range = st.slider("Price Range (₹)", price_min, price_max, (price_min, price_max))
 
    st.divider()
    st.caption(f"Total records: **{len(df):,}**")
 
# ── Filter ────────────────────────────────────────────────────────────────────
fdf = df[
    df["Category_by_gender"].isin(sel_gender) &
    df["Category"].isin(sel_cat) &
    df["Discount_Price (in Rs.)"].between(price_range[0], price_range[1])
]
 
# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("# 👗 Reliance Trends Fashion Analytics")
st.markdown(f"Showing **{len(fdf):,}** products after filters")
 
# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
metrics = [
    (k1, "📦 Products", f"{len(fdf):,}"),
    (k2, "🏷️ Brands", f"{fdf['Brand'].nunique()}"),
    (k3, "💰 Avg Price", f"₹{fdf['Discount_Price (in Rs.)'].mean():,.0f}"),
    (k4, "📉 Avg Discount", f"{fdf['Discount_Percentage'].mean():.1f}%"),
    (k5, "💸 Max Savings", f"₹{fdf['Price_Difference'].max():,.0f}"),
]
for col, label, val in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)
 
st.markdown("<br>", unsafe_allow_html=True)
 
# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "💰 Pricing Analysis", "🏷️ Brand Insights",
    "🤖 ML Model", "🔍 Data Explorer"
])
 
# ═══════════════════════════════════════════════════════════
# TAB 1 — Overview
# ═══════════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns(2)
 
    with c1:
        st.markdown('<p class="section-header">Products by Category</p>', unsafe_allow_html=True)
        cat_count = fdf["Category"].value_counts().reset_index()
        cat_count.columns = ["Category", "Count"]
        fig = px.bar(cat_count, x="Count", y="Category", orientation="h",
                     color="Count", color_continuous_scale="Purples")
        fig.update_layout(**PLOTLY_THEME, margin=dict(l=10, r=10, t=10, b=10),
                          coloraxis_showscale=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
 
    with c2:
        st.markdown('<p class="section-header">Gender Distribution</p>', unsafe_allow_html=True)
        gen_count = fdf["Category_by_gender"].value_counts().reset_index()
        gen_count.columns = ["Gender", "Count"]
        fig = px.pie(gen_count, names="Gender", values="Count",
                     color_discrete_sequence=["#a855f7","#ec4899","#06b6d4","#f59e0b"])
        fig.update_layout(**PLOTLY_THEME, margin=dict(l=10, r=10, t=10, b=10), height=320)
        fig.update_traces(textfont_color="white")
        st.plotly_chart(fig, use_container_width=True)
 
    c3, c4 = st.columns(2)
 
    with c3:
        st.markdown('<p class="section-header">Category × Gender Heatmap</p>', unsafe_allow_html=True)
        heat = fdf.groupby(["Category", "Category_by_gender"]).size().reset_index(name="Count")
        pivot = heat.pivot(index="Category", columns="Category_by_gender", values="Count").fillna(0)
        fig = px.imshow(pivot, color_continuous_scale="Purples", text_auto=True)
        fig.update_layout(**PLOTLY_THEME, margin=dict(l=10, r=10, t=10, b=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
 
    with c4:
        st.markdown('<p class="section-header">Discount Distribution</p>', unsafe_allow_html=True)
        fig = px.histogram(fdf, x="Discount_Percentage", nbins=30,
                           color_discrete_sequence=["#a855f7"])
        fig.update_layout(**PLOTLY_THEME, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Discount %", yaxis_title="Count", height=320)
        st.plotly_chart(fig, use_container_width=True)
 
# ═══════════════════════════════════════════════════════════
# TAB 2 — Pricing
# ═══════════════════════════════════════════════════════════
with tab2:
    c1, c2 = st.columns(2)
 
    with c1:
        st.markdown('<p class="section-header">Original vs Discounted Price by Category</p>',
                    unsafe_allow_html=True)
        price_cat = fdf.groupby("Category").agg(
            Avg_Original=("Original_Price (in Rs.)", "mean"),
            Avg_Discounted=("Discount_Price (in Rs.)", "mean")
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Original", x=price_cat["Category"],
                             y=price_cat["Avg_Original"], marker_color="#6d28d9"))
        fig.add_trace(go.Bar(name="Discounted", x=price_cat["Category"],
                             y=price_cat["Avg_Discounted"], marker_color="#ec4899"))
        fig.update_layout(**PLOTLY_THEME, barmode="group",
                          margin=dict(l=10, r=10, t=10, b=10), height=340)
        st.plotly_chart(fig, use_container_width=True)
 
    with c2:
        st.markdown('<p class="section-header">Price Spread by Gender</p>', unsafe_allow_html=True)
        fig = px.box(fdf, x="Category_by_gender", y="Discount_Price (in Rs.)",
                     color="Category_by_gender",
                     color_discrete_sequence=["#a855f7","#ec4899","#06b6d4","#f59e0b"])
        fig.update_layout(**PLOTLY_THEME, showlegend=False,
                          margin=dict(l=10, r=10, t=10, b=10), height=340)
        st.plotly_chart(fig, use_container_width=True)
 
    c3, c4 = st.columns(2)
 
    with c3:
        st.markdown('<p class="section-header">Avg Discount % by Category</p>', unsafe_allow_html=True)
        disc_cat = fdf.groupby("Category")["Discount_Percentage"].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(disc_cat, x="Category", y="Discount_Percentage",
                     color="Discount_Percentage", color_continuous_scale="RdPu")
        fig.update_layout(**PLOTLY_THEME, coloraxis_showscale=False,
                          margin=dict(l=10, r=10, t=10, b=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
 
    with c4:
        st.markdown('<p class="section-header">Price Difference Distribution</p>', unsafe_allow_html=True)
        fig = px.violin(fdf, y="Price_Difference", x="Category_by_gender",
                        color="Category_by_gender", box=True,
                        color_discrete_sequence=["#a855f7","#ec4899","#06b6d4","#f59e0b"])
        fig.update_layout(**PLOTLY_THEME, showlegend=False,
                          margin=dict(l=10, r=10, t=10, b=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
 
# ═══════════════════════════════════════════════════════════
# TAB 3 — Brand Insights
# ═══════════════════════════════════════════════════════════
with tab3:
    top_n = st.slider("Top N Brands", 5, 20, 10)
    top_brands = fdf["Brand"].value_counts().head(top_n).index.tolist()
    bdf = fdf[fdf["Brand"].isin(top_brands)]
 
    c1, c2 = st.columns(2)
 
    with c1:
        st.markdown('<p class="section-header">Products per Brand</p>', unsafe_allow_html=True)
        bc = bdf["Brand"].value_counts().reset_index()
        bc.columns = ["Brand", "Count"]
        fig = px.bar(bc, x="Brand", y="Count", color="Count",
                     color_continuous_scale="Purples")
        fig.update_layout(**PLOTLY_THEME, coloraxis_showscale=False,
                          margin=dict(l=10, r=10, t=10, b=10), height=340,
                          xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
 
    with c2:
        st.markdown('<p class="section-header">Avg Discount % per Brand</p>', unsafe_allow_html=True)
        bd = bdf.groupby("Brand")["Discount_Percentage"].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(bd, x="Brand", y="Discount_Percentage", color="Discount_Percentage",
                     color_continuous_scale="RdPu")
        fig.update_layout(**PLOTLY_THEME, coloraxis_showscale=False,
                          margin=dict(l=10, r=10, t=10, b=10), height=340,
                          xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
 
    st.markdown('<p class="section-header">Brand × Category Distribution</p>', unsafe_allow_html=True)
    brand_cat = bdf.groupby(["Brand","Category"]).size().reset_index(name="Count")
    fig = px.bar(brand_cat, x="Brand", y="Count", color="Category",
                 color_discrete_sequence=["#a855f7","#ec4899","#06b6d4","#f59e0b","#10b981","#f43f5e"])
    fig.update_layout(**PLOTLY_THEME, margin=dict(l=10, r=10, t=10, b=10),
                      height=360, xaxis_tickangle=-35)
    st.plotly_chart(fig, use_container_width=True)
 
# ═══════════════════════════════════════════════════════════
# TAB 4 — ML Model
# ═══════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🤖 XGBoost Category Classifier")
    st.markdown("Trains a model to predict product **Category** from Brand, Gender, and Price features.")
 
    col_params, col_results = st.columns([1, 2])
 
    with col_params:
        st.markdown('<p class="section-header">Model Parameters</p>', unsafe_allow_html=True)
        max_depth = st.select_slider("Max Depth", [3, 5, 10, 15, 20], value=10)
        lr = st.select_slider("Learning Rate", [0.01, 0.05, 0.1, 0.2], value=0.1)
        n_est = st.select_slider("N Estimators", [50, 100, 200], value=100)
        test_size = st.slider("Test Split %", 10, 40, 20)
        run_model = st.button("🚀 Train Model", use_container_width=True)
 
    with col_results:
        if run_model:
            with st.spinner("Training XGBoost…"):
                mdf = fdf.copy()
                le = LabelEncoder()
                mdf["Brand_enc"] = le.fit_transform(mdf["Brand"].fillna("Unknown"))
                mdf["Gender_enc"] = le.fit_transform(mdf["Category_by_gender"].fillna("Unknown"))
                mdf["Cat_enc"] = le.fit_transform(mdf["Category"].fillna("Unknown"))
                label_names = le.classes_
 
                X = mdf[["Brand_enc","Gender_enc",
                          "Discount_Price (in Rs.)","Original_Price (in Rs.)","Price_Difference"]]
                y = mdf["Cat_enc"]
                X = X.fillna(0)
 
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size/100, random_state=42)
 
                model = xgb.XGBClassifier(
                    objective="multi:softmax",
                    num_class=len(y.unique()),
                    max_depth=max_depth,
                    learning_rate=lr,
                    n_estimators=n_est,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    use_label_encoder=False,
                    eval_metric="mlogloss",
                    verbosity=0,
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
 
            st.success(f"✅ Model trained! Accuracy: **{acc*100:.1f}%**")
 
            # Feature importance
            st.markdown('<p class="section-header">Feature Importance</p>', unsafe_allow_html=True)
            feat_names = ["Brand","Gender","Discount Price","Original Price","Price Diff"]
            fi = pd.DataFrame({"Feature": feat_names, "Importance": model.feature_importances_})
            fi = fi.sort_values("Importance", ascending=True)
            fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale="Purples")
            fig.update_layout(**PLOTLY_THEME, coloraxis_showscale=False,
                              margin=dict(l=10, r=10, t=10, b=10), height=280)
            st.plotly_chart(fig, use_container_width=True)
 
            # Confusion matrix
            st.markdown('<p class="section-header">Confusion Matrix</p>', unsafe_allow_html=True)
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(cm, x=label_names, y=label_names,
                            color_continuous_scale="Purples", text_auto=True)
            fig.update_layout(**PLOTLY_THEME, margin=dict(l=10, r=10, t=10, b=10), height=380)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("👈 Set parameters and click **Train Model** to see results.")
 
# ═══════════════════════════════════════════════════════════
# TAB 5 — Data Explorer
# ═══════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 🔍 Raw Data Explorer")
    c1, c2 = st.columns([3, 1])
    with c1:
        search = st.text_input("🔎 Search Description", placeholder="e.g. cotton shirt")
    with c2:
        sort_col = st.selectbox("Sort by", ["Discount_Percentage", "Discount_Price (in Rs.)",
                                            "Original_Price (in Rs.)", "Price_Difference"])
 
    display_df = fdf.copy()
    if search:
        display_df = display_df[display_df["Description"].str.contains(search, case=False, na=False)]
 
    display_df = display_df.sort_values(sort_col, ascending=False)
 
    show_cols = ["Brand", "Description", "Category", "Category_by_gender",
                 "Original_Price (in Rs.)", "Discount_Price (in Rs.)",
                 "Discount_Percentage", "Price_Difference"]
    show_cols = [c for c in show_cols if c in display_df.columns]
 
    st.dataframe(
        display_df[show_cols].reset_index(drop=True).head(500),
        use_container_width=True,
        height=450,
    )
 
    st.caption(f"Showing up to 500 of {len(display_df):,} matching rows")
 
    csv = display_df[show_cols].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download filtered CSV", csv, "filtered_data.csv", "text/csv")
 