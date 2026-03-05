import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(page_title="Data Analysis App", layout="wide")

# Title
st.title("📊 Simple Data Analysis using Streamlit")

st.write("Upload a CSV file to analyze your dataset.")

# File uploader
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:

    # Read data
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df)

    # Dataset shape
    st.subheader("Dataset Shape")
    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    # Column selection
    st.subheader("Select Column")
    column = st.selectbox("Choose column", df.columns)

    # Statistics
    if df[column].dtype != 'object':
        st.subheader("Statistical Summary")
        st.write(df[column].describe())

        # Plot
        st.subheader("Histogram")
        fig, ax = plt.subplots()
        ax.hist(df[column])
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    else:
        st.warning("Selected column is categorical (not numeric).")

    # Correlation
    st.subheader("Correlation Matrix")
    corr = df.corr(numeric_only=True)

    fig2, ax2 = plt.subplots()
    cax = ax2.matshow(corr)
    fig2.colorbar(cax)

    ax2.set_xticks(range(len(corr.columns)))
    ax2.set_yticks(range(len(corr.columns)))

    ax2.set_xticklabels(corr.columns, rotation=90)
    ax2.set_yticklabels(corr.columns)

    st.pyplot(fig2)

else:
    st.info("Please upload a CSV file to start analysis.")
