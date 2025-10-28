# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

# ------------------------- PAGE CONFIG -------------------------
st.set_page_config(
    page_title="How Education Drives Economic Growth",
    layout="wide",
    page_icon="🎓",
)

# ------------------------- PAGE STYLE -------------------------
st.markdown("""
    <style>
    .main {
        background-color: #fafafa;
        padding: 20px;
        border-radius: 10px;
    }
    .nav-link {
        display: inline-block;
        margin-right: 25px;
        padding: 8px 15px;
        background-color: #0078ff;
        color: white;
        border-radius: 6px;
        text-decoration: none;
        font-weight: 500;
    }
    .nav-link:hover {
        background-color: #005fcc;
        color: #fff;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------- HEADER -------------------------
st.title("🎓 How Education Drives Economic Growth")
st.caption("Exploring the relationship between education, healthcare, and economic performance worldwide.")

# ------------------------- NAVIGATION BAR -------------------------
nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)
with nav_col1:
    st.markdown('<a href="#overview" class="nav-link">Overview</a>', unsafe_allow_html=True)
with nav_col2:
    st.markdown('<a href="#eda" class="nav-link">Data Insights</a>', unsafe_allow_html=True)
with nav_col3:
    st.markdown('<a href="#correlation" class="nav-link">Correlation</a>', unsafe_allow_html=True)
with nav_col4:
    st.markdown('<a href="#prediction" class="nav-link">Prediction</a>', unsafe_allow_html=True)

st.markdown("---")

# ------------------------- LOAD DATA -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data\data.csv")
    return df

df = load_data()

# ------------------------- OVERVIEW -------------------------
st.header("📘 Dataset Overview")
st.write(f"**Total Countries:** {len(df)}")
st.dataframe(df.head())

# Basic stats
st.subheader("Summary Statistics")
st.write(df.describe())

# ------------------------- UNIVARIATE ANALYSIS -------------------------
st.header("📊 Data Insights")

cont1, cont2 = st.columns(2)

with cont1:
    st.subheader("GDP per Capita Categories")
    df_cat = df['GDP per Capita Category'].value_counts().reset_index()
    df_cat.columns = ['GDP per Capita Category', 'Count']
    fig = px.bar(
        df_cat,
        x='GDP per Capita Category',
        y='Count',
        color='GDP per Capita Category',
        title='Distribution of GDP per Capita Categories',
        text='Count'
    )
    fig.update_traces(textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

with cont2:
    st.subheader("Average Literacy Rate by Continent")
    fig = px.bar(
        df.groupby("Continent")["Literacy Rate"].mean().reset_index(),
        x="Continent",
        y="Literacy Rate",
        color="Continent",
        text_auto=".2f",
        title="Average Literacy Rate per Continent"
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------------- CORRELATION -------------------------
st.header("🔗 Correlation Insights")

corr_cols = ['Literacy Rate', 'Physician Density', 'GDP (Current USD)',
             'GDP Growth (% Annual)', 'GDP per Capita (Current USD)', 'Unemployment Rate (%)']

corr = df[corr_cols].corr()
fig = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    title="Correlation Heatmap: Education vs Economy Indicators"
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------- BIVARIATE ANALYSIS -------------------------
st.subheader("Literacy Rate vs GDP per Capita")
fig = px.scatter(
    df,
    x="Literacy Rate",
    y="GDP per Capita (Current USD)",
    color="Continent",
    size="GDP (Current USD)",
    hover_name="Country",
    trendline="ols",
    title="Higher Literacy Often Leads to Higher GDP per Capita"
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------- PREDICTIVE MODEL -------------------------
st.header("🧠 Simple Prediction Model")

X = df[["Literacy Rate", "Physician Density"]]
y = df["GDP per Capita (Current USD)"]

model = LinearRegression()
model.fit(X, y)
df["Predicted GDP per Capita"] = model.predict(X)

fig = px.scatter(
    df,
    x="GDP per Capita (Current USD)",
    y="Predicted GDP per Capita",
    color="Continent",
    hover_name="Country",
    title="Actual vs Predicted GDP per Capita"
)
st.plotly_chart(fig, use_container_width=True)

st.success("✅ Interactive Dashboard Ready — Explore the Data and Insights!")

# ------------------------- FOOTER -------------------------
st.markdown("---")
st.caption("Created by Arif | Streamlit Dashboard | © 2025")
