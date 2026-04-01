import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import joblib
import os
from datetime import datetime

# Import paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "scaled_rfm_data.pkl")
KMEANS_MODEL_PATH = os.path.join(BASE_DIR, "models", "kmeans_model.pkl")
CUSTOMER_SEGMENTS_PATH = os.path.join(BASE_DIR, "outputs", "customer_segments.csv")
SEGMENT_PRODUCTS_PATH = os.path.join(BASE_DIR, "outputs", "segment_products.csv")

# Set Page Config
st.set_page_config(page_title="SegmentX: Customer Intelligence", layout="wide")

# Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    .stMetric {
        background-color: #1f2937;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #374151;
    }
    h1, h2, h3 {
        color: #60a5fa;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not os.path.exists(CUSTOMER_SEGMENTS_PATH):
        return None, None
    df = pd.read_csv(CUSTOMER_SEGMENTS_PATH, index_col='Customer ID')
    
    # Load raw cleaned data for time-series analysis
    RAW_CLEANED_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_retail_data.csv")
    if os.path.exists(RAW_CLEANED_PATH):
        df_raw = pd.read_csv(RAW_CLEANED_PATH, parse_dates=['InvoiceDate'])
    else:
        df_raw = None
    return df, df_raw

@st.cache_resource
def load_model():
    if not os.path.exists(KMEANS_MODEL_PATH) or not os.path.exists(SCALED_DATA_PATH):
        return None, None
    model = joblib.load(KMEANS_MODEL_PATH)
    data_dict = joblib.load(SCALED_DATA_PATH)
    return model, data_dict

def main():
    # Load Data & Model
    df, df_raw = load_data()
    model, data_dict = load_model()

    if df is None or model is None:
        st.error("Project data or models not found. Please run the pipeline scripts first.")
        return

    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["Overview", "Segment Profiles", "Customer Lookup"])

    # Sidebar Filter
    segments_list = df['Segment'].unique().tolist()
    selected_segments = st.sidebar.multiselect("Filter Segments", segments_list, default=segments_list)
    df_filtered = df[df['Segment'].isin(selected_segments)]

    if page == "Overview":
        # Project Overview Section
        st.title("🛍️ SegmentX: E-Commerce Behavioral Intelligence")
        st.markdown(f"""
        <div style="background-color: #1a202c; padding: 25px; border-radius: 15px; border-left: 5px solid #60a5fa; margin-bottom: 30px;">
            <p style="font-size: 1.1em;">SegmentX is a professional behavioral intelligence platform. It transforms e-commerce transactions into actionable segments using RFM and K-Means++. Features include revenue forecasting, Pareto analysis, churn probability, and product affinity mapping to maximize customer retention and mission-critical marketing ROI.</p>
        </div>
        """, unsafe_allow_html=True)

        # Top Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Customers", f"{len(df_filtered):,}")
        col2.metric("Avg. Recency", f"{df_filtered['Recency'].mean():.1f} days")
        col3.metric("Avg. Frequency", f"{df_filtered['Frequency'].mean():.1f} orders")
        col4.metric("Avg. Revenue", f"£{df_filtered['Monetary'].mean():,.2f}")

        st.markdown("---")

        # Visualization Row 1: Distribution & PCA
        v1, v2 = st.columns(2)

        with v1:
            st.subheader("Customer Distribution by Segment")
            fig, ax = plt.subplots(figsize=(8, 6))
            df['Segment'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=sns.color_palette('viridis'), ax=ax)
            ax.set_ylabel("")
            st.pyplot(fig)

        with v2:
            st.subheader("2D Segment Projection (PCA)")
            # Recompute PCA for selected data
            X_scaled = data_dict['rfm_scaled']
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            pca_df = pd.DataFrame(X_pca, columns=['PCA1', 'PCA2'], index=X_scaled.index)
            pca_df['Segment'] = df['Segment']
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.scatterplot(x='PCA1', y='PCA2', hue='Segment', data=pca_df, palette='viridis', alpha=0.7, ax=ax)
            st.pyplot(fig)

        st.markdown("---")
        # --- Advanced Forecasting Section ---
        st.subheader("📉 Advanced Forecasting & Growth Metrics")
        t1, t2 = st.columns(2)
        
        with t1:
            st.write("**Monthly Revenue Trends**")
            if df_raw is not None:
                # Aggregate by Month
                df_raw['Month'] = df_raw['InvoiceDate'].dt.to_period('M').astype(str)
                df_raw['Revenue'] = df_raw['Quantity'] * df_raw['Price']
                monthly_rev = df_raw.groupby('Month')['Revenue'].sum().reset_index()
                
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.lineplot(x='Month', y='Revenue', data=monthly_rev, marker='o', color='#60a5fa', ax=ax)
                plt.xticks(rotation=45)
                plt.grid(True, linestyle='--', alpha=0.6)
                st.pyplot(fig)
            else: st.info("Raw data not available for time-series.")

        with t2:
            st.write("**Revenue Contribution by Segment (Pareto)**")
            seg_rev = df.groupby('Segment')['Monetary'].sum().sort_values(ascending=False).reset_index()
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x='Segment', y='Monetary', data=seg_rev, palette='viridis', ax=ax)
            plt.ylabel("Total Revenue (GBP)")
            st.pyplot(fig)

        st.markdown("---")
        
        # Extraordinary Feature: Export & Churn Insights
        e1, e2 = st.columns(2)
        with e1:
            st.subheader("📥 Export Segment List")
            st.write(f"Download the list of **{len(df_filtered)}** customers in the selected segments for your next email campaign.")
            csv = df_filtered.to_csv().encode('utf-8')
            st.download_button("Download CSV", data=csv, file_name='customer_segments_export.csv', mime='text/csv')
            
        with e2:
            st.subheader("🚨 Behavioral Analytics")
            # Predictive Churn Insight: Aggregated for selection
            high_risk = len(df_filtered[df_filtered['Recency'] > 90])
            risk_pct = (high_risk / len(df_filtered)) * 100
            st.write(f"**Selection Overview**: {risk_pct:.1f}% Customers are beyond a 90-day purchase gap.")
            if risk_pct > 30:
                st.warning("⚠️ High overall churn risk detected in selected segments.")
            else:
                st.success("✅ Healthy retention rate for these segments.")

    elif page == "Segment Profiles":
        st.subheader("Cluster Behavioral Profiles")
        
        # Heatmap of Mean Stats
        profile_stats = df.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean()
        # Scale for heatmap
        profile_norm = (profile_stats - profile_stats.min()) / (profile_stats.max() - profile_stats.min())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(profile_norm.T, annot=True, cmap='RdYlGn', ax=ax)
        st.pyplot(fig)
        
        st.markdown("#### Mean Values Table")
        st.dataframe(profile_stats.style.format("{:.2f}"))

        # Detailed Stats by Metric
        metric_choice = st.selectbox("Select Metric for Detail", ["Recency", "Frequency", "Monetary"])
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxenplot(x='Segment', y=metric_choice, data=df, palette='viridis', ax=ax)
        plt.yscale('log') if metric_choice in ['Frequency', 'Monetary'] else None
        st.pyplot(fig)

        # New Section: Top Products per Segment
        st.markdown("---")
        st.subheader("🛍️ Top 10 Products by Segment")
        st.write("Understand what each group actually buys to tailor your next campaign.")
        
        if os.path.exists(SEGMENT_PRODUCTS_PATH):
            all_top_prods = pd.read_csv(SEGMENT_PRODUCTS_PATH)
            
            # Create columns for the selected segments (up to 3 for better layout)
            display_segs = selected_segments[:3]
            cols = st.columns(len(display_segs))
            
            for i, seg in enumerate(display_segs):
                with cols[i]:
                    st.markdown(f"**{seg}**")
                    seg_prods = all_top_prods[all_top_prods['Segment'] == seg].head(10)
                    if not seg_prods.empty:
                        # Clean description (truncate if too long)
                        seg_prods['Description'] = seg_prods['Description'].str.slice(0, 30) + '...'
                        st.table(seg_prods[['Description', 'Quantity']].set_index('Description'))
                    else:
                        st.info("No data for this segment.")
        else:
            st.warning("Product affinity data not found. Please run the evaluation pipeline.")

    elif page == "Customer Lookup":
        st.subheader("Identify Customer Segment")
        customer_id = st.number_input("Enter Customer ID", min_value=int(df.index.min()), max_value=int(df.index.max()), step=1)
        
        if customer_id in df.index:
            cust_data = df.loc[customer_id]
            st.success(f"Customer {customer_id} is a **{cust_data['Segment']}**")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Recency", f"{cust_data['Recency']} days")
            c2.metric("Frequency", f"{cust_data['Frequency']} orders")
            c3.metric("Monetary", f"£{cust_data['Monetary']:,.2f}")
            
            st.markdown("---")
            # Advanced Customer Metrics
            st.subheader("🛡️ Predictive Insights")
            ci1, ci2 = st.columns(2)
            
            # 1. Statistical Churn Probability (Simple Exponential Decay)
            avg_rec = df['Recency'].mean() 
            churn_prob = 1 - np.exp(-cust_data['Recency'] / (avg_rec * 1.5))
            churn_pct = min(max(churn_prob * 100, 0), 100) # Clamp 0-100
            
            ci1.metric("Churn Probability", f"{churn_pct:.1f}%", delta=f"{churn_pct-50:.1f}% risk factor")
            
            # 2. Predicted Lifetime Value
            avg_order = cust_data['Monetary'] / cust_data['Frequency']
            projected_clv = cust_data['Monetary'] + (avg_order * cust_data['Frequency'])
            ci2.metric("Projected 1Y-CLV", f"£{projected_clv:,.2f}")

            # Recommendation
            st.markdown("#### Marketing Recommendation")
            recommendations = {
                "Champions": "Send loyalty rewards, exclusive early access, and personalized thank-you notes.",
                "Loyal Customers": "Offer multi-buy discounts, upsell related categories, and request reviews.",
                "At-Risk": "Send 'We Miss You' discounts, limited-time offers, and personalized product highlights.",
                "Lost/Hibernating": "Aggressive win-back discounts or deprioritize marketing spend to focus on retention of others."
            }
            st.info(recommendations.get(cust_data['Segment'], "Maintain regular communication."))
        else:
            st.warning("Customer ID not found in the dataset.")

if __name__ == "__main__":
    main()
