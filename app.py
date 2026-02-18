import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(page_title="Customer Segmentation App", layout="wide")

st.title("🛍 Customer Segmentation Using K-Means")
st.write("Segment customers based on Age, Income, and Spending Score")

# ----------------------------
# Create Simple Dataset
# ----------------------------
data = pd.DataFrame({
    "CustomerID": range(1, 21),
    "Age": [25, 34, 45, 23, 40, 36, 29, 50, 48, 33,
            27, 41, 39, 30, 52, 28, 46, 37, 31, 44],
    "Annual Income (k$)": [15, 40, 60, 20, 55, 50, 30, 70, 65, 45,
                           25, 58, 52, 35, 75, 28, 62, 48, 33, 68],
    "Spending Score (1-100)": [39, 81, 6, 77, 40, 76, 94, 3, 72, 14,
                               99, 35, 60, 92, 5, 88, 20, 55, 97, 10]
})

st.subheader("📊 Customer Dataset")
st.dataframe(data)

# ----------------------------
# Sidebar Settings
# ----------------------------
st.sidebar.header("⚙ Clustering Settings")

features = st.sidebar.multiselect(
    "Select Features",
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
    default=["Annual Income (k$)", "Spending Score (1-100)"]
)

k = st.sidebar.slider("Select Number of Clusters", 2, 5, 3)

# ----------------------------
# Clustering Logic
# ----------------------------
if len(features) >= 2:

    X = data[features]

    # Scale Data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans Model
    model = KMeans(n_clusters=k, random_state=42)
    clusters = model.fit_predict(X_scaled)

    data["Cluster"] = clusters

    st.subheader("🔍 Clustered Data")
    st.dataframe(data)

    # ----------------------------
    # Visualization
    # ----------------------------
    st.subheader("📈 Cluster Visualization")

    fig, ax = plt.subplots()
    sns.scatterplot(
        x=features[0],
        y=features[1],
        hue="Cluster",
        data=data,
        palette="Set2",
        s=120
    )

    plt.title("Customer Segments")
    st.pyplot(fig)

    # ----------------------------
    # Cluster Summary
    # ----------------------------
    st.subheader("📌 Cluster Summary (Average Values)")
    st.write(data.groupby("Cluster")[features].mean())

else:
    st.warning("Please select at least 2 features for clustering.")
