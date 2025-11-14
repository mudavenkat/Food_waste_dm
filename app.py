import io
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error

from mlxtend.frequent_patterns import apriori, association_rules


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Food Waste Reduction using Restaurant Data Mining", page_icon="🍲", layout="wide")


# -----------------------------
# Constants & Helpers
# -----------------------------
REQUIRED_COLUMNS = [
    "Type_of_Food",
    "Number_of_Guests",
    "Event_Type",
    "Quantity_of_Food",
    "Storage_Conditions",
    "Purchase_History",
    "Seasonality",
    "Preparation_Method",
    "Geographical_Location",
    "Pricing",
    "Wastage_Food_Amount",
]


def load_csv(file) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(file)
        return df
    except Exception:
        return None


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize and map incoming column names to the required canonical names.
    - Strips spaces, replaces spaces/dashes with underscores, collapses repeats
    - Case-insensitive mapping to REQUIRED_COLUMNS names
    """
    df = df.copy()
    canon_map = {
        "type_of_food": "Type_of_Food",
        "number_of_guests": "Number_of_Guests",
        "event_type": "Event_Type",
        "quantity_of_food": "Quantity_of_Food",
        "storage_conditions": "Storage_Conditions",
        "purchase_history": "Purchase_History",
        "seasonality": "Seasonality",
        "preparation_method": "Preparation_Method",
        "geographical_location": "Geographical_Location",
        "pricing": "Pricing",
        "wastage_food_amount": "Wastage_Food_Amount",
    }

    def norm_name(c: str) -> str:
        s = str(c).strip().replace("-", "").replace(" ", "")
        # collapse multiple underscores
        while "__" in s:
            s = s.replace("__", "_")
        key = s.lower()
        return canon_map.get(key, s)

    df = df.rename(columns={c: norm_name(c) for c in df.columns})
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # String trim
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()

    # Normalize Pricing to ordinal if textual
    if "Pricing" in df.columns:
        mapping = {"low": 1, "medium": 2, "med": 2, "high": 3}
        maybe_num = pd.to_numeric(df["Pricing"], errors="coerce")
        txt = df["Pricing"].astype(str).str.lower().map(mapping)
        df["Pricing"] = txt.fillna(maybe_num)

    # Numeric coercion for main numeric fields
    for c in ["Number_of_Guests", "Quantity_of_Food", "Wastage_Food_Amount", "Pricing"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Only keep expected columns if present
    keep = [c for c in REQUIRED_COLUMNS if c in df.columns]
    df = df[keep]
    df = coerce_types(df)

    # Handle missing: fill categoricals with "Unknown" and numerics with median
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in cat_cols:
        df[c] = df[c].fillna("Unknown")
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    # Derive a binary high waste label for mining rules
    if "Wastage_Food_Amount" in df.columns:
        thr = np.nanpercentile(df["Wastage_Food_Amount"], 66)
        df["High_Waste_Flag"] = (df["Wastage_Food_Amount"] > thr).astype(int)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])
    return pre


# -----------------------------
# EDA
# -----------------------------
def show_eda(df: pd.DataFrame):
    st.markdown("### 📊 Exploratory Data Analysis")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("*Summary (numeric)*")
        st.dataframe(df.describe(include=[np.number]).T)
    with col2:
        st.markdown("*Correlation Heatmap*")
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols) >= 2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(df[num_cols].corr(numeric_only=True), cmap="YlGnBu", ax=ax)
            st.pyplot(fig)
        else:
            st.info("Not enough numeric columns for correlation heatmap.")

    st.markdown("*Food Type vs Avg Waste*")
    if "Type_of_Food" in df.columns and "Wastage_Food_Amount" in df.columns:
        agg = df.groupby("Type_of_Food")["Wastage_Food_Amount"].mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.barplot(x=agg.index, y=agg.values, palette="viridis", ax=ax)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
        st.pyplot(fig)

    st.markdown("*Event Type vs Waste*")
    if "Event_Type" in df.columns and "Wastage_Food_Amount" in df.columns:
        agg = df.groupby("Event_Type")["Wastage_Food_Amount"].mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.barplot(x=agg.index, y=agg.values, palette="magma", ax=ax)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
        st.pyplot(fig)

    st.markdown("*Guests vs Waste*")
    if {"Number_of_Guests", "Wastage_Food_Amount"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.lineplot(x=df["Number_of_Guests"], y=df["Wastage_Food_Amount"], marker="o", ax=ax)
        st.pyplot(fig)


# -----------------------------
# Prediction (RandomForestRegressor)
# -----------------------------
def train_predictor(df: pd.DataFrame):
    if "Wastage_Food_Amount" not in df.columns:
        return None
    target = "Wastage_Food_Amount"
    X = df.drop(columns=[target, "High_Waste_Flag"], errors="ignore")
    y = df[target]

    pre = build_preprocessor(X)
    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(n_estimators=300, random_state=42))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {"r2": float(r2_score(y_test, preds)), "mae": float(mean_absolute_error(y_test, preds))}
    return model, metrics


# -----------------------------
# Clustering (KMeans, 3 clusters labeled)
# -----------------------------
def run_kmeans(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    needed = ["Number_of_Guests", "Quantity_of_Food", "Wastage_Food_Amount", "Pricing"]
    cols = [c for c in needed if c in df.columns]
    if len(cols) < 2:
        return None
    X = df[cols].copy()
    X = X.fillna(X.median())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(Xs)
    out = df.copy()
    out["cluster_id"] = labels
    # Label clusters by avg waste
    waste_means = out.groupby("cluster_id")["Wastage_Food_Amount"].mean().sort_values()
    rank_map = {cid: i for i, cid in enumerate(waste_means.index)}  # 0 lowest
    label_map = {0: "Low", 1: "Medium", 2: "High"}
    out["cluster_label"] = out["cluster_id"].map(rank_map).map(label_map)
    return out


# -----------------------------
# Association Rules (Apriori)
# -----------------------------
def mine_rules(df: pd.DataFrame):
    # Build transactional one-hot from categoricals and coarse bins
    work = df.copy()
    # Make a categorical High/Medium/Low waste for rules
    if "Wastage_Food_Amount" in work.columns:
        q33, q66 = np.nanpercentile(work["Wastage_Food_Amount"], [33, 66])
        def wl(v):
            if v <= q33: return "Low"
            if v <= q66: return "Medium"
            return "High"
        work["WasteLevel"] = work["Wastage_Food_Amount"].apply(wl)

    cat_cols = [
        "Type_of_Food","Event_Type","Storage_Conditions","Purchase_History","Seasonality","Preparation_Method","Geographical_Location","WasteLevel"
    ]
    cat_cols = [c for c in cat_cols if c in work.columns]
    if not cat_cols:
        return pd.DataFrame()

    basket = pd.get_dummies(work[cat_cols].astype(str), prefix=cat_cols).astype(int)
    freq = apriori(basket, min_support=0.1, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    # Focus on rules implying High waste
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    return rules


# -----------------------------
# Recommendations
# -----------------------------
def make_recommendations(df: pd.DataFrame, clustered: Optional[pd.DataFrame], rules: pd.DataFrame) -> List[str]:
    recs: List[str] = []
    
    # 1. Dynamic Storage Analysis
    if "Storage_Conditions" in df.columns:
        storage_waste = df.groupby("Storage_Conditions")["Wastage_Food_Amount"].agg(['mean', 'count'])
        problematic_storage = storage_waste[storage_waste['mean'] > storage_waste['mean'].median()]
        for condition in problematic_storage.index:
            recs.append(f"Storage condition '{condition}' shows {problematic_storage.loc[condition, 'mean']:.1f} average waste - review and improve storage protocols.")
    
    # 2. Preparation Method Analysis
    if "Preparation_Method" in df.columns:
        prep_waste = df.groupby("Preparation_Method")["Wastage_Food_Amount"].mean()
        worst_methods = prep_waste[prep_waste > prep_waste.quantile(0.75)]
        for method, waste in worst_methods.items():
            recs.append(f"Preparation method '{method}' associated with high waste ({waste:.1f} units) - consider portion control and batch optimization.")
    
    # 3. Dynamic Price-Waste Analysis
    if {"Pricing", "Wastage_Food_Amount"}.issubset(df.columns):
        # Use quartiles instead of fixed thresholds
        price_threshold = df["Pricing"].quantile(0.25)  # bottom 25%
        waste_threshold = df["Wastage_Food_Amount"].quantile(0.75)  # top 25%
        if ((df["Pricing"] <= price_threshold) & (df["Wastage_Food_Amount"] > waste_threshold)).any():
            recs.append(f"Items priced below {price_threshold:.2f} show high waste (>{waste_threshold:.1f} units) - review pricing strategy.")
    
    # 4. Enhanced Cluster Analysis
    if clustered is not None and "cluster_label" in clustered.columns:
        cluster_stats = clustered.groupby("cluster_label").agg({
            "Wastage_Food_Amount": ["mean", "count"],
            "Number_of_Guests": "mean",
            "Quantity_of_Food": "mean"
        })
        for label in cluster_stats.index:
            stats = cluster_stats.loc[label]
            if label == "High":
                recs.append(f"High waste cluster identified ({stats[('Wastage_Food_Amount', 'count')]} instances) "
                          f"with {stats[('Number_of_Guests', 'mean')]:.0f} average guests and "
                          f"{stats[('Quantity_of_Food', 'mean')]:.0f} food quantity - optimize portions.")
    
    # 5. Enhanced Association Rules
    if not rules.empty:
        # Sort by lift and confidence
        important_rules = rules.sort_values(['lift', 'confidence'], ascending=False)
        for _, r in important_rules.head(5).iterrows():
            if "WasteLevel_High" in r["consequents"]:
                recs.append(f"High waste risk pattern found: {', '.join(r['antecedents'])} "
                          f"(confidence: {r['confidence']:.2%}, lift: {r['lift']:.2f}) - "
                          f"monitor these conditions closely.")

    # 6. Seasonal Analysis (if available)
    if "Seasonality" in df.columns:
        seasonal_waste = df.groupby("Seasonality")["Wastage_Food_Amount"].mean()
        high_waste_seasons = seasonal_waste[seasonal_waste > seasonal_waste.mean()]
        for season, waste in high_waste_seasons.items():
            recs.append(f"Higher waste observed in {season} ({waste:.1f} units) - adjust ordering and preparation strategies.")

    return list(set(recs))  # Remove duplicates


# -----------------------------
# UI
# -----------------------------
st.title("🍲 Food Waste Reduction using Restaurant Data Mining")
st.caption("Upload your data to uncover waste drivers, predict waste, and get actionable recommendations.")

with st.sidebar:
    st.header("Navigation")
    section = st.radio("Go to", ["📤 Upload Data", "📊 EDA", "🤖 Prediction", "🧩 Clustering", "🔗 Association Rules", "💡 Recommendations"], index=0)
    st.divider()
    st.markdown("Model Settings")
    k_clusters = 3

st.markdown("---")

sample = (
    "Type_of_Food,Number_of_Guests,Event_Type,Quantity_of_Food,Storage_Conditions,Purchase_History,Seasonality,Preparation_Method,Geographical_Location,Pricing,Wastage_Food_Amount\n"
    "Meat,310,Corporate,450,Refrigerated,Regular,All Seasons,Buffet,Urban,Low,25\n"
)

if section == "📤 Upload Data":
    st.markdown("### 📤 Upload CSV")
    st.download_button("Download sample CSV", data=sample, file_name="sample_food_waste.csv")
    file = st.file_uploader("Upload .csv file", type=["csv"]) 
    if not file:
        st.info("Please upload a CSV to continue.")
        st.stop()
    df_raw = load_csv(file)
    if df_raw is None:
        st.error("Failed to read the file. Ensure it's a valid CSV.")
        st.stop()
    # Normalize headers before any checks
    df_raw = normalize_headers(df_raw)
    missing = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing:
        st.warning(f"Missing expected columns: {', '.join(missing)}. Proceeding with available columns.")
    df = preprocess(df_raw)
    st.success(f"Loaded {len(df)} rows.")
    st.dataframe(df.head(25), use_container_width=True)
    st.session_state["df"] = df

else:
    if "df" not in st.session_state:
        st.info("Go to 'Upload Data' first and upload a CSV.")
        st.stop()
    df = st.session_state["df"]

    if section == "📊 EDA":
        show_eda(df)

    elif section == "🤖 Prediction":
        st.markdown("### 🤖 Predict Wastage (RandomForestRegressor)")
        res = train_predictor(df)
        if res is None:
            st.info("Target column 'Wastage_Food_Amount' not found.")
        else:
            model, metrics = res
            colm1, colm2 = st.columns(2)
            with colm1:
                st.metric("R²", f"{metrics['r2']:.3f}")
            with colm2:
                st.metric("MAE", f"{metrics['mae']:.2f}")
            st.success("Model trained successfully on your data.")

    elif section == "🧩 Clustering":
        st.markdown("### 🧩 KMeans Clustering (3 clusters)")
        clustered = run_kmeans(df)
        if clustered is None:
            st.info("Not enough numeric fields to cluster. Ensure guests/quantity/waste are present.")
        else:
            st.session_state["clustered"] = clustered
            st.write(clustered["cluster_label"].value_counts())
            st.dataframe(clustered[[
                c for c in [
                    "Type_of_Food","Event_Type","Number_of_Guests","Quantity_of_Food","Pricing","Wastage_Food_Amount","cluster_label"
                ] if c in clustered.columns
            ]].head(50), use_container_width=True)

    elif section == "🔗 Association Rules":
        st.markdown("### 🔗 Association Rule Mining (Apriori)")
        rules = mine_rules(df)
        if rules.empty:
            st.info("No rules found with current data/support thresholds.")
        else:
            st.dataframe(rules[["antecedents","consequents","support","confidence","lift"]].head(30))
        st.session_state["rules"] = rules

    elif section == "💡 Recommendations":
        st.markdown("### 💡 Recommendations")
        clustered = st.session_state.get("clustered")
        rules = st.session_state.get("rules", pd.DataFrame())
        recs = make_recommendations(df, clustered, rules)
        if recs:
            for r in recs:
                st.markdown(f"- {r}")
        else:
            st.info("No specific recommendations. Try mining rules and clustering first.")