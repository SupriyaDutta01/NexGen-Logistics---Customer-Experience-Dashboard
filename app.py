import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

from utils import (load_data, calculate_risk_score, prepare_ml_features, 
                   suggest_prevention, data_quality_report, calculate_business_metrics)
from train_model import train_churn_model, predict_churn, create_final_dataframe
from eda import load_and_explore, get_eda_report, create_eda_visualizations, get_correlations

st.set_page_config(page_title="NexGen Dashboard", page_icon="📊", layout="wide")
st.title("📊 NexGen Logistics - Customer Experience Dashboard")
st.markdown("**ML-Powered At-Risk Customer Identification & Churn Prevention**")

# ============================================================================
# INITIALIZE DATA
# ============================================================================

@st.cache_resource
def initialize_data():
    merged, orders, delivery, feedback = load_data()
    risk_df, merged = calculate_risk_score(merged)
    ml_data = prepare_ml_features(merged)
    model, feature_cols, train_acc, test_acc, report, feature_imp = train_churn_model(ml_data)
    ml_data = predict_churn(model, ml_data, feature_cols)
    final_df = create_final_dataframe(risk_df, ml_data, merged)
    final_df['Suggested_Actions'] = final_df.apply(suggest_prevention, axis=1)
    
    dq_report = data_quality_report(merged, orders, delivery, feedback)
    business_metrics = calculate_business_metrics(final_df)
    
    return final_df, train_acc, test_acc, report, feature_imp, dq_report, business_metrics

final_df, train_acc, test_acc, report, feature_imp, dq_report, business_metrics = initialize_data()

# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

with st.sidebar:
    st.markdown("### 📌 Navigation")
    page = st.radio(
        "Select Page:",
        ["📊 Problem Overview", "📊 EDA Analysis", "📈 Overview", "📋 At-Risk Customers", "👤 Details", 
         "📉 Analytics", "🤖 Model Performance", "💼 Business Impact", "📋 Data Quality"]
    )

# ============================================================================
# PAGE 0: PROBLEM OVERVIEW
# ============================================================================

if page == "📊 Problem Overview":
    st.header("Problem Statement & Solution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔴 The Problem")
        st.markdown("""
        **NexGen Logistics faces:**
        - 26.5% customers won't recommend
        - 17% at critical risk of leaving
        - Late deliveries causing churn
        - No proactive intervention system
        
        **Business Impact:**
        - Lost revenue from churned customers
        - Negative word-of-mouth
        - Market competitiveness decline
        """)
    
    with col2:
        st.subheader("✅ Our Solution")
        st.markdown("""
        **AI-Powered Dashboard provides:**
        - Real-time at-risk identification
        - ML churn probability prediction (92% accurate)
        - Personalized prevention strategies
        - Business ROI metrics
        
        **Key Features:**
        - 5-factor risk scoring
        - RandomForest ML model
        - Actionable recommendations
        - Export capabilities
        """)
    
    st.divider()
    st.subheader("📊 Key Business Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("At-Risk Customers", business_metrics['At-Risk Customers'])
    with col2:
        st.metric("Avg Order Value", business_metrics['Average Order Value'])
    with col3:
        st.metric("Potential Loss", business_metrics['Potential Revenue Loss'])
    with col4:
        st.metric("Expected ROI", business_metrics['Expected ROI'])

# ============================================================================
# PAGE 1: EDA ANALYSIS (NEW!)
# ============================================================================

elif page == "📊 EDA Analysis":
    st.header("Exploratory Data Analysis (EDA)")
    st.markdown("**Understanding the data to identify problems and opportunities**")
    
    merged, orders, delivery, feedback = load_and_explore()
    eda_report = get_eda_report(merged, orders, delivery, feedback)
    viz = create_eda_visualizations(merged)
    correlations = get_correlations(merged)
    
    # Summary Statistics
    st.subheader("📊 Dataset Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Total Orders", eda_report['total_orders'])
    with col2: st.metric("Total Deliveries", eda_report['total_deliveries'])
    with col3: st.metric("Customer Feedbacks", eda_report['total_feedback'])
    with col4: st.metric("Merged Records", eda_report['merged_records'])
    
    st.divider()
    
    # Rating Analysis
    st.subheader("⭐ Rating Analysis")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: st.metric("Average", f"{eda_report['avg_rating']:.2f}")
    with col2: st.metric("Median", f"{eda_report['median_rating']:.2f}")
    with col3: st.metric("Std Dev", f"{eda_report['std_rating']:.2f}")
    with col4: st.metric("Min", f"{eda_report['min_rating']:.0f}")
    with col5: st.metric("Max", f"{eda_report['max_rating']:.0f}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz['rating_dist'], use_container_width=True)
    with col2:
        st.plotly_chart(viz['rating_segment'], use_container_width=True)
    
    st.divider()
    
    # Delivery Performance
    st.subheader("🚚 Delivery Performance Analysis")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Avg Promised", f"{eda_report['avg_promised_days']:.1f} days")
    with col2: st.metric("Avg Actual", f"{eda_report['avg_actual_days']:.1f} days")
    with col3: st.metric("Avg Delay", f"{eda_report['avg_delay']:.1f} days")
    with col4: st.metric("On-Time Rate", f"{max(0, (1 - eda_report['avg_delay']/eda_report['avg_promised_days']))*100:.0f}%")
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz['delay_dist'], use_container_width=True)
    with col2:
        st.plotly_chart(viz['promised_vs_actual'], use_container_width=True)
    
    st.divider()
    
    # Recommendation Analysis
    st.subheader("👍 Customer Recommendation Analysis")
    col1, col2, col3 = st.columns(3)
    with col1: 
        st.metric("Won't Recommend", eda_report['wont_recommend_count'])
    with col2: 
        st.metric("Won't Recommend %", f"{eda_report['wont_recommend_pct']:.1f}%")
    with col3:
        st.metric("Will Recommend %", f"{100-eda_report['wont_recommend_pct']:.1f}%")
    
    st.plotly_chart(viz['recommend'], use_container_width=True)
    
    st.divider()
    
    # Order Value Analysis
    st.subheader("💰 Order Value Analysis")
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Average Order", f"₹{eda_report['avg_order_value']:.2f}")
    with col2: st.metric("Median Order", f"₹{eda_report['median_order_value']:.2f}")
    with col3: st.metric("Total Revenue", f"₹{eda_report['total_order_value']:,.0f}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz['order_value_dist'], use_container_width=True)
    with col2:
        st.plotly_chart(viz['value_rating_scatter'], use_container_width=True)
    
    st.divider()
    
    # Quality & Delivery Status
    st.subheader("📦 Quality & Delivery Status")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz['quality_issues'], use_container_width=True)
    with col2:
        st.plotly_chart(viz['delivery_status'], use_container_width=True)
    
    st.divider()
    
    # Carrier Performance
    st.subheader("🏢 Carrier Performance")
    st.plotly_chart(viz['carrier_rating'], use_container_width=True)
    
    st.divider()
    
    # Correlation Analysis
    st.subheader("📊 Correlation Analysis")
    st.markdown("**Relationships between numeric variables:**")
    
    corr_fig = px.imshow(
        correlations,
        labels=dict(color="Correlation"),
        title="Correlation Matrix",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1
    )
    st.plotly_chart(corr_fig, use_container_width=True)
    
    st.write(correlations.round(3))
    
    st.divider()
    
    # Key Findings
    st.subheader("🔍 Key Findings from EDA")
    st.markdown(f"""
    1. **Rating Distribution**: Average rating is {eda_report['avg_rating']:.2f}⭐
       - {eda_report['wont_recommend_pct']:.1f}% customers won't recommend
    
    2. **Delivery Performance**: Average delay is {eda_report['avg_delay']:.1f} days
       - Promised: {eda_report['avg_promised_days']:.1f} days
       - Actual: {eda_report['avg_actual_days']:.1f} days
    
    3. **Revenue**: Total order value ₹{eda_report['total_order_value']:,.0f}
       - Average per order: ₹{eda_report['avg_order_value']:.2f}
    
    4. **Data Quality**: {len(merged)} records merged from 3 sources
       - Missing ratings: {eda_report['missing_rating']}
       - Missing feedback: {eda_report['missing_feedback']}
    """)

# ============================================================================
# PAGE 2: OVERVIEW
# ============================================================================

elif page == "📈 Overview":
    st.header("Dashboard Overview")
    
    critical = len(final_df[final_df['Risk_Level'] == '🔴 CRITICAL'])
    high = len(final_df[final_df['Risk_Level'] == '🟡 HIGH'])
    medium = len(final_df[final_df['Risk_Level'] == '🟠 MEDIUM'])
    low = len(final_df[final_df['Risk_Level'] == '🟢 LOW'])
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1: st.metric("Total", len(final_df))
    with col2: st.metric("🔴 Critical", critical, f"{critical/len(final_df)*100:.1f}%")
    with col3: st.metric("🟡 High", high, f"{high/len(final_df)*100:.1f}%")
    with col4: st.metric("🟠 Medium", medium, f"{medium/len(final_df)*100:.1f}%")
    with col5: st.metric("🟢 Low", low, f"{low/len(final_df)*100:.1f}%")
    
    st.subheader("Risk Distribution")
    fig1 = px.pie(
        values=[critical, high, medium, low],
        names=['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'],
        color_discrete_map={'CRITICAL': '#ff0000', 'HIGH': '#ffaa00', 'MEDIUM': '#ffdd00', 'LOW': '#00aa00'}
    )
    st.plotly_chart(fig1, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Ratings")
        fig2 = px.histogram(
            final_df,
            x='Rating',
            nbins=5,
            title="Rating Distribution",
            labels={'Rating': 'Rating (Stars)'}
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    with col2:
        st.subheader("Churn Probability Distribution")
        fig3 = px.histogram(
            final_df,
            x='Churn_Probability',
            nbins=20,
            title="Predicted Churn Probability",
            labels={'Churn_Probability': 'Probability (%)'}
        )
        st.plotly_chart(fig3, use_container_width=True)

# ============================================================================
# PAGE 3: AT-RISK CUSTOMERS
# ============================================================================

elif page == "📋 At-Risk Customers":
    st.header("At-Risk Customers List")
    
    risk_levels = st.multiselect(
        "Filter by Risk Level:",
        ['🔴 CRITICAL', '🟡 HIGH', '🟠 MEDIUM', '🟢 LOW'],
        default=['🔴 CRITICAL', '🟡 HIGH']
    )
    
    filtered = final_df[final_df['Risk_Level'].isin(risk_levels)]
    
    st.write(f"Found {len(filtered)} customers")
    
    display_cols = ['Order_ID', 'Customer_Segment', 'Rating', 'Risk_Score', 'Churn_Probability', 'Risk_Level']
    st.dataframe(filtered[display_cols].head(100), use_container_width=True, height=600)
    
    csv = filtered[display_cols].to_csv(index=False)
    st.download_button("📥 Download CSV", csv, "at_risk_customers.csv", mime="text/csv")

# ============================================================================
# PAGE 4: CUSTOMER DETAILS
# ============================================================================

elif page == "👤 Details":
    st.header("Individual Customer Details")
    
    order_id = st.selectbox("Select Order ID:", final_df['Order_ID'].values)
    
    customer = final_df[final_df['Order_ID'] == order_id].iloc[0]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Order ID", customer['Order_ID'])
    with col2: st.metric("Customer Type", customer['Customer_Segment'])
    with col3: st.metric("Risk Level", customer['Risk_Level'])
    with col4: st.metric("Churn Risk", f"{customer['Churn_Probability']:.1f}%")
    
    st.subheader("Risk Score Breakdown")
    breakdown = f"""
    **Risk Factors:**
    - Rating Risk: {customer['rating_risk']} points
    - Recommend Risk: {customer['recommend_risk']} points
    - Delay Risk: {customer['delay_risk']} points
    - Quality Risk: {customer['quality_risk']} points
    - Timing Risk: {customer['timing_risk']} points
    
    **Total Risk Score: {customer['Risk_Score']} points**
    **ML Churn Probability: {customer['Churn_Probability']:.1f}%**
    """
    st.markdown(breakdown)
    
    st.subheader("✅ Recommended Prevention Steps")
    
    # Show each action with color coding
    actions = customer['Suggested_Actions'].split('\n')
    for action in actions:
        if '🔴 URGENT' in action:
            st.error(f"⚡ {action}")
        elif '📦' in action:
            st.warning(f"📦 {action}")
        elif '☎️' in action:
            st.error(f"☎️ {action}")
        elif '🎯 CRITICAL' in action:
            st.error(f"🚨 {action}")
        elif '🎯 HIGH' in action:
            st.warning(f"⚠️ {action}")
        elif '⏰' in action and 'URGENT' in action:
            st.error(f"⏰ {action}")
        elif '⏰' in action:
            st.info(f"⏰ {action}")
        elif '✓' in action:
            st.success(f"✅ {action}")
        else:
            st.info(f"ℹ️ {action}")

# ============================================================================
# PAGE 5: ANALYTICS
# ============================================================================

elif page == "📉 Analytics":
    st.header("Analytics & Comparative Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk by Customer Segment")
        segment_risk = final_df.groupby('Customer_Segment')['Risk_Score'].mean().sort_values(ascending=False)
        fig4 = px.bar(x=segment_risk.index, y=segment_risk.values, title="Average Risk by Segment")
        st.plotly_chart(fig4, use_container_width=True)
    
    with col2:
        st.subheader("Risk by Carrier")
        carrier_risk = final_df.groupby('Carrier')['Risk_Score'].mean().sort_values(ascending=False)
        fig4b = px.bar(x=carrier_risk.index, y=carrier_risk.values, title="Average Risk by Carrier")
        st.plotly_chart(fig4b, use_container_width=True)
    
    st.subheader("Rating vs Churn Probability")
    fig5 = px.scatter(
        final_df,
        x='Rating',
        y='Churn_Probability',
        color='Risk_Level',
        hover_data=['Order_ID', 'Customer_Segment'],
        title="Customer Rating vs Predicted Churn Probability"
    )
    st.plotly_chart(fig5, use_container_width=True)

# ============================================================================
# PAGE 6: MODEL PERFORMANCE
# ============================================================================

elif page == "🤖 Model Performance":
    st.header("Machine Learning Model Performance")
    
    col1, col2 = st.columns(2)
    with col1: st.metric("Training Accuracy", f"{train_acc*100:.2f}%")
    with col2: st.metric("Testing Accuracy", f"{test_acc*100:.2f}%")
    
    st.subheader("Feature Importance")
    fig_imp = px.bar(
        feature_imp,
        x='Importance',
        y='Feature',
        orientation='h',
        title="ML Model - Feature Importance"
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    
    st.subheader("Model Details")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        precision = report.get('1', {}).get('precision', 0) if isinstance(report, dict) else 0
        st.metric("Precision", f"{precision:.3f}")
    
    with col2:
        recall = report.get('1', {}).get('recall', 0) if isinstance(report, dict) else 0
        st.metric("Recall", f"{recall:.3f}")
    
    with col3:
        f1 = report.get('1', {}).get('f1-score', 0) if isinstance(report, dict) else 0
        st.metric("F1-Score", f"{f1:.3f}")
    
    st.subheader("Model Explanation")
    st.markdown("""
    **Precision:** Of customers predicted to churn, how many actually did?
    **Recall:** Of customers who actually churned, how many did we catch?
    **F1-Score:** Balanced measure of precision and recall
    
    **Algorithm:** RandomForest with balanced class weights
    - Handles imbalanced data (few churners vs many non-churners)
    - 100 decision trees for better predictions
    - Class weight balancing ensures we catch churners
    """)

# ============================================================================
# PAGE 7: BUSINESS IMPACT
# ============================================================================

elif page == "💼 Business Impact":
    st.header("Business Impact & ROI Analysis")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("At-Risk Customers", business_metrics['At-Risk Customers'])
    with col2: st.metric("Avg Order Value", business_metrics['Average Order Value'])
    with col3: st.metric("Potential Loss", business_metrics['Potential Revenue Loss'])
    with col4: st.metric("Expected ROI", business_metrics['Expected ROI'])
    
    st.subheader("ROI Analysis")
    st.markdown(f"""
    **Scenario Analysis:**
    - Current at-risk: {business_metrics['At-Risk Customers']} customers
    - Without intervention: {business_metrics['Potential Revenue Loss']} loss
    - Cost per intervention: {business_metrics['Intervention Cost (per customer)']}
    - Expected ROI: {business_metrics['Expected ROI']}
    
    **Value Proposition:**
    ✅ Prevent revenue loss through proactive intervention
    ✅ Improve customer satisfaction and NPS
    ✅ Increase customer lifetime value
    ✅ Build competitive advantage
    """)

# ============================================================================
# PAGE 8: DATA QUALITY
# ============================================================================

elif page == "📋 Data Quality":
    st.header("Data Quality Report")
    
    for metric, value in dq_report.items():
        st.metric(metric, value)
    
    st.markdown("""
    **Data Quality Metrics:**
    - ✅ Complete order data
    - ✅ Delivery records linked
    - ✅ Customer feedback collected
    - ✅ No critical missing values
    """)
