# app.py — Streamlit Dashboard
# ============================================
# Project: How Education Drives Economic Growth
# Author: Your Name
# ============================================

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# ------------------------------------------------
# 🎨 Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="How Education Drives Economic Growth",
    layout="wide",
    page_icon="🎓"
)

# ------------------------------------------------
# 🌟 Custom Page Styling
# ------------------------------------------------
st.markdown("""
    <style>
        .main { background-color: #f9fafb; }
        h1, h2, h3 { color: #2c3e50; }
        .stMetric { background-color: #ffffff; border-radius: 10px; padding: 10px; }
        .stDataFrame { background-color: #ffffff; }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# 📂 Load Data
# ------------------------------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return df

st.title("🎓 How Education Drives Economic Growth")
st.write("This interactive dashboard explores how education and healthcare indicators impact economic prosperity across countries.")

df = load_data("data/data.csv")

# ------------------------------------------------
# 🧾 Display Basic Dataset Information
# ------------------------------------------------
st.header("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("🌍 Countries", df['Country'].nunique())
col2.metric("📘 Avg Literacy Rate", f"{df['Literacy Rate'].mean():.2f}%")
col3.metric("💰 Avg GDP per Capita", f"${df['GDP per Capita (Current USD)'].mean():,.0f}")
col4.metric("💼 Avg Unemployment", f"{df['Unemployment Rate (%)'].mean():.2f}%")

st.markdown("---")

with st.expander("🧠 View Raw Data"):
    st.dataframe(df.head(10))

# ------------------------------------------------
# 🧹 Data Preprocessing
# ------------------------------------------------
st.header("🧹 Data Preprocessing")

# Check duplicates
duplicates = df.duplicated().sum()
st.write(f"**🔁 Duplicates found:** {duplicates}")

# Drop duplicates if any
if duplicates > 0:
    df = df.drop_duplicates()
    st.success("✅ Duplicates removed successfully!")

# Check data types
st.subheader("Data Types")
st.dataframe(df.dtypes)

# Handle missing values
st.subheader("Missing Values")
missing = df.isnull().sum()
st.dataframe(missing[missing > 0])

# Convert numeric columns if needed
num_cols = ['Literacy Rate', 'Physician Density', 'GDP (Current USD)', 
            'GDP Growth (% Annual)', 'GDP per Capita (Current USD)', 
            'Unemployment Rate (%)']

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

st.success("✅ Data cleaned and numeric types ensured.")

st.markdown("---")

# ------------------------------------------------
# 📈 Univariate Analysis
# ------------------------------------------------
st.header("📈 Univariate Analysis")

# Sidebar filter for continent
continent_filter = st.sidebar.selectbox("🌎 Filter by Continent", ["All"] + list(df["Continent"].unique()))
if continent_filter != "All":
    df = df[df["Continent"] == continent_filter]

st.subheader("Distribution of Numerical Columns")

num_cols = ['Literacy Rate', 'Physician Density', 'GDP Growth (% Annual)',
            'GDP per Capita (Current USD)', 'Unemployment Rate (%)']

for col in num_cols:
    fig = px.histogram(
        df, x=col, nbins=30, color_discrete_sequence=["#2980b9"],
        title=f"Distribution of {col}", opacity=0.8
    )
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=20, r=20, t=40, b=20),
        title_x=0.5
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ------------------------------------------------
# 🗂️ Categorical Analysis
# ------------------------------------------------
st.header("🗂️ Categorical Columns")

cat_cols = ['GDP per Capita Category', 'Continent']
for col in cat_cols:
    fig = px.bar(
        df[col].value_counts().reset_index(),
        x='index', y=col, color='index',
        color_discrete_sequence=px.colors.qualitative.Pastel,
        title=f"Distribution of {col}"
    )
    fig.update_layout(showlegend=False, xaxis_title=col, yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ------------------------------------------------
# 🌍 Correlation Heatmap
# ------------------------------------------------
st.header("🔗 Correlation Between Numeric Variables")

corr = df[num_cols].corr()
fig_corr = px.imshow(
    corr, text_auto=True, color_continuous_scale="Viridis",
    title="Correlation Heatmap"
)
fig_corr.update_layout(margin=dict(l=30, r=30, t=60, b=30))
st.plotly_chart(fig_corr, use_container_width=True)

st.success("✅ Univariate and correlation analysis completed successfully!")
