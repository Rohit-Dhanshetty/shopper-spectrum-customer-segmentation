import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Shopper Spectrum")
st.subheader("Customer Segmentation & Product Recommendation System")

st.markdown("---")

st.success("Application Started Successfully")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("👥 Customers", "4338")

with col2:
    st.metric("🛍 Products", "3952")

with col3:
    st.metric("📦 Transactions", "22464")

with col4:
    st.metric("💰 Revenue", "3.0M")


# ===========================
# Sidebar Navigation
# ===========================

st.sidebar.title("🛒 Shopper Spectrum")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🛍 Product Recommendation",
        "👥 Customer Segmentation",
        "📊 Cluster Insights",
        "ℹ About Project"
    ]
)

if page == "🏠 Home":

    import plotly.express as px

    df = pd.read_csv("final_cleaned_dataset.csv")

    st.title("🏠 Dashboard")

    st.write(
        "Welcome to **Shopper Spectrum**, an End-to-End Machine Learning project for Customer Segmentation and Product Recommendation."
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Customers", f"{df['CustomerID'].nunique():,}")

    with c2:
        st.metric("Products", f"{df['Description'].nunique():,}")

    with c3:
        st.metric("Transactions", f"{df['InvoiceNo'].nunique():,}")

    with c4:
        st.metric("Revenue", f"₹ {df['TotalAmount'].sum():,.0f}")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("🌍 Top 10 Countries")

        country_sales = (
            df.groupby("Country")["TotalAmount"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            country_sales,
            x="Country",
            y="TotalAmount",
            color="TotalAmount"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("📦 Top Selling Products")

        top_products = (
            df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            top_products,
            x="Quantity",
            y="Description",
            orientation="h",
            color="Quantity"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("📈 Monthly Revenue")

    df["InvoiceDate"] = (
        df["InvoiceDate"]
        .astype(str)
        .str.replace(".", ":", regex=False)
    )
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        format="%d-%m-%Y %H:%M",
        errors="coerce"
    )
    df = df.dropna(subset=["InvoiceDate"])

    monthly = (
        df.groupby(df["InvoiceDate"].dt.to_period("M"))["TotalAmount"]
        .sum()
        .reset_index()
    )

    monthly["InvoiceDate"] = monthly["InvoiceDate"].astype(str)

    fig = px.line(
        monthly,
        x="InvoiceDate",
        y="TotalAmount",
        markers=True
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("🏆 Top Customers")

    top_customer = (
        df.groupby("CustomerID")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.bar(
        top_customer,
        x="CustomerID",
        y="TotalAmount",
        color="TotalAmount"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("💡 Business Insights")

    st.success("""
• High Value customers generate maximum revenue.

• United Kingdom contributes the highest sales.

• Product recommendation improves cross-selling.

• Repeat customers should receive loyalty rewards.

• At-Risk customers need retention campaigns.
""")

elif page == "🛍 Product Recommendation":

    st.title("🛍 Product Recommendation System")

    similarity_df = joblib.load("similarity.pkl")

    st.info(
        "Select any product to get the Top 5 most similar product recommendations."
    )

    st.divider()

    product = st.selectbox(
        "🔍 Search Product",
        sorted(similarity_df.columns)
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.metric("Selected Product", product)

    with col2:
        st.metric(
            "Available Products",
            len(similarity_df.columns)
        )

    st.divider()

    if st.button("🚀 Recommend Products", use_container_width=True):

        recommendations = (
            similarity_df[product]
            .sort_values(ascending=False)
            .iloc[1:6]
        )

        st.success(
            f"Top 5 products similar to **{product}**"
        )

        recommendation_df = pd.DataFrame({
            "Recommended Product": recommendations.index,
            "Similarity Score": recommendations.values.round(4)
        })

        st.dataframe(
            recommendation_df,
            use_container_width=True
        )

        st.subheader("📊 Similarity Scores")

        fig = px.bar(
            recommendation_df,
            x="Similarity Score",
            y="Recommended Product",
            orientation="h",
            color="Similarity Score",
            text="Similarity Score"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info("""
### Recommendation Summary

✔ Based on Item-Based Collaborative Filtering

✔ Similarity calculated using Cosine Similarity

✔ Higher score means products are more similar

✔ Useful for Cross-Selling and Upselling
""")
elif page == "👥 Customer Segmentation":

    st.title("👥 Customer Segmentation")

    scaler = joblib.load("scaler.pkl")
    kmeans = joblib.load("kmeans_model.pkl")

    st.info(
        "Enter customer RFM values to predict the customer segment."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "📅 Recency (Days)",
            min_value=0,
            value=30
        )

    with col2:
        frequency = st.number_input(
            "🛒 Frequency",
            min_value=1,
            value=5
        )

    with col3:
        monetary = st.number_input(
            "💰 Monetary",
            min_value=0.0,
            value=1000.0
        )

    st.divider()

    if st.button("🎯 Predict Customer Segment", use_container_width=True):

        data = [[recency, frequency, monetary]]

        scaled = scaler.transform(data)

        cluster = kmeans.predict(scaled)[0]

        segment = {
            0: "🌟 High Value Customer",
            1: "🙂 Regular Customer",
            2: "🛍 Occasional Customer",
            3: "⚠ At Risk Customer"
        }

        st.success(f"Predicted Segment : {segment[cluster]}")

        st.divider()

        if cluster == 0:

            st.success("""
### 🌟 High Value Customer

Business Action

• Offer VIP Membership

• Loyalty Rewards

• Premium Recommendations

• Exclusive Discounts
""")

        elif cluster == 1:

            st.info("""
### 🙂 Regular Customer

Business Action

• Personalized Offers

• Bundle Discounts

• Email Marketing

• Festival Campaigns
""")

        elif cluster == 2:

            st.warning("""
### 🛍 Occasional Customer

Business Action

• Product Recommendations

• Discount Coupons

• Seasonal Promotions

• Cashback Offers
""")

        else:

            st.error("""
### ⚠ At Risk Customer

Business Action

• Win-back Campaign

• Heavy Discount

• Personalized Emails

• Customer Retention Strategy
""")

        st.divider()

        st.subheader("📊 Input Summary")

        summary = pd.DataFrame({
            "Feature": ["Recency", "Frequency", "Monetary"],
            "Value": [recency, frequency, monetary]
        })

        st.dataframe(summary, use_container_width=True)

elif page == "📊 Cluster Insights":

    import plotly.express as px

    st.title("📊 Customer Cluster Insights")

    cluster = pd.read_csv("cluster_profile.csv")

    st.markdown("### Cluster Summary")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Segments", len(cluster))

    with c2:
        st.metric("Total Customers",
                  cluster["Customer_Count"].sum())

    with c3:
        st.metric("Highest Monetary",
                  round(cluster["Monetary"].max(), 2))

    with c4:
        st.metric("Lowest Recency",
                  round(cluster["Recency"].min(), 2))

    st.divider()

    st.subheader("Cluster Profile")

    st.dataframe(cluster, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            cluster,
            x="Segment",
            y="Customer_Count",
            color="Segment",
            text="Customer_Count",
            title="Customer Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig2 = px.pie(
            cluster,
            names="Segment",
            values="Customer_Count",
            hole=.55,
            title="Customer Share"
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    fig3 = px.scatter(
        cluster,
        x="Recency",
        y="Monetary",
        size="Frequency",
        color="Segment",
        hover_name="Segment",
        size_max=50,
        title="RFM Cluster Visualization"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    st.subheader("Business Interpretation")

    for i, row in cluster.iterrows():

        st.success(f"""
### {row['Segment']}

👥 Customers : {row['Customer_Count']}

📅 Avg Recency : {round(row['Recency'], 2)}

🛒 Avg Frequency : {round(row['Frequency'], 2)}

💰 Avg Monetary : ₹ {round(row['Monetary'], 2)}
""")

    st.divider()

    st.subheader("Business Recommendations")

    st.info("""
🟢 High Value Customers
- Provide VIP Membership
- Exclusive Discounts
- Loyalty Rewards

🟡 Regular Customers
- Personalized Email Campaigns
- Bundle Offers

🟠 Occasional Customers
- Festival Discounts
- Product Recommendations

🔴 At Risk Customers
- Win-back Campaigns
- Cashback Coupons
- Limited Time Offers
""")

elif page == "ℹ About Project":

    st.title("ℹ About Shopper Spectrum")

    st.markdown("""
    ## 🛒 Project Overview

    Shopper Spectrum is an End-to-End Machine Learning project developed to
    analyze customer purchasing behaviour and recommend similar products
    for an E-Commerce business.

    The project combines Customer Segmentation using RFM Analysis &
    K-Means Clustering with an Item-Based Product Recommendation System
    powered by Cosine Similarity.
    """)

    st.divider()

    st.subheader("📂 Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("👥 Customers", "4,338")
        st.metric("🛍 Products", "3,877")
        st.metric("📦 Transactions", "18,532")

    with col2:
        st.metric("🌍 Countries", "37")
        st.metric("💰 Revenue", "₹ 8.91M")
        st.metric("📊 Segments", "4")

    st.divider()

    st.subheader("⚙ Machine Learning Workflow")

    st.success("""
    ✅ Data Cleaning

    ✅ Feature Engineering

    ✅ Exploratory Data Analysis

    ✅ RFM Analysis

    ✅ StandardScaler

    ✅ K-Means Clustering

    ✅ Customer Segmentation

    ✅ Item-Based Collaborative Filtering

    ✅ Cosine Similarity

    ✅ Streamlit Dashboard
    """)

    st.divider()

    st.subheader("🛠 Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.info("""
### Programming

• Python

• Pandas

• NumPy
""")

    with tech2:
        st.info("""
### Machine Learning

• Scikit-Learn

• KMeans

• Cosine Similarity
""")

    with tech3:
        st.info("""
### Dashboard

• Streamlit

• Plotly

• Joblib
""")

    st.divider()

    st.subheader("🚀 Key Features")

    st.write("""
- Customer Segmentation using RFM Analysis

- Product Recommendation using Cosine Similarity

- Interactive Dashboard

- Business Insights

- Cluster Analysis

- Data Visualization

- Customer Prediction Module
""")

    st.divider()

    st.subheader("📈 Business Benefits")

    st.success("""
✔ Identify High Value Customers

✔ Improve Customer Retention

✔ Increase Cross Selling

✔ Personalized Recommendations

✔ Better Marketing Campaigns

✔ Data Driven Decision Making
""")

    st.divider()

    st.subheader("👨‍💻 Developer")

    st.info("""
**Name:** Rohit Dhanshetty

**Role:** Data Analyst | Machine Learning Enthusiast

**Project:** Shopper Spectrum

**Tools Used:** Python, Pandas, Scikit-Learn, Streamlit, Plotly
""")

    st.divider()

    st.success("🎉 Thank you for exploring Shopper Spectrum!")
