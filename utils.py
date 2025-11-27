import pandas as pd
import numpy as np

def load_data():
    """Load all 3 CSV files"""
    orders = pd.read_csv('data/orders.csv')
    delivery = pd.read_csv('data/delivery_performance.csv')
    feedback = pd.read_csv('data/customer_feedback.csv')
    
    merged = orders.merge(delivery, on='Order_ID', how='left')
    merged = merged.merge(feedback, on='Order_ID', how='left')
    return merged, orders, delivery, feedback

def data_quality_report(merged, orders, delivery, feedback):
    """Generate data quality metrics"""
    report = {
        'Total Orders': len(orders),
        'Delivery Records': len(delivery),
        'Customer Feedbacks': len(feedback),
        'Merged Records': len(merged),
        'Missing Ratings': merged['Rating'].isna().sum(),
        'Missing Feedback': merged['Feedback_Text'].isna().sum(),
        'Data Completeness': f"{(1 - merged.isna().sum().sum() / (len(merged) * len(merged.columns))) * 100:.1f}%"
    }
    return report

def calculate_risk_score(merged):
    """Calculate risk score for each customer"""
    risk_df = pd.DataFrame()
    risk_df['Order_ID'] = merged['Order_ID']
    risk_df['Rating'] = merged['Rating'].fillna(3)
    risk_df['Customer_Segment'] = merged['Customer_Segment']
    
    merged['Days_Delayed'] = merged['Actual_Delivery_Days'] - merged['Promised_Delivery_Days']
    
    risk_df['rating_risk'] = np.where(merged['Rating'] <= 2, 100, 0)
    risk_df['recommend_risk'] = np.where(merged['Would_Recommend'] == 'No', 50, 0)
    risk_df['delay_risk'] = np.where(merged['Days_Delayed'] > 2, 30, 0)
    risk_df['quality_risk'] = np.where(merged['Quality_Issue'] != 'Perfect', 40, 0)
    risk_df['timing_risk'] = np.where(merged['Issue_Category'] == 'Timing', 20, 0)
    
    risk_df['Risk_Score'] = (
        risk_df['rating_risk'] + risk_df['recommend_risk'] +
        risk_df['delay_risk'] + risk_df['quality_risk'] + risk_df['timing_risk']
    )
    
    def categorize_risk(score):
        if score >= 150: return '🔴 CRITICAL'
        elif score >= 100: return '🟡 HIGH'
        elif score >= 50: return '🟠 MEDIUM'
        else: return '🟢 LOW'
    
    risk_df['Risk_Level'] = risk_df['Risk_Score'].apply(categorize_risk)
    
    return risk_df, merged

def prepare_ml_features(merged):
    """Prepare features for ML model - FIXED VERSION"""
    ml_data = merged.copy()
    ml_data['Days_Delayed'] = ml_data['Actual_Delivery_Days'] - ml_data['Promised_Delivery_Days']
    ml_data['Had_Quality_Issue'] = np.where(
        ml_data['Quality_Issue'].notna() & (ml_data['Quality_Issue'] != 'Perfect'), 1, 0
    )
    ml_data['Delivery_Status_Num'] = ml_data['Delivery_Status'].map({
        'On-Time': 0, 'Slightly-Delayed': 1, 'Severely-Delayed': 2
    })
    ml_data['Segment_Num'] = ml_data['Customer_Segment'].map({
        'Individual': 0, 'SMB': 1, 'Enterprise': 2
    })
    ml_data['Priority_Num'] = ml_data['Priority'].map({
        'Economy': 0, 'Standard': 1, 'Express': 2
    })
    ml_data['Rating_Num'] = ml_data['Rating'].fillna(3)
    ml_data['Order_Value'] = ml_data['Order_Value_INR']
    ml_data['Wont_Recommend'] = np.where(ml_data['Would_Recommend'] == 'No', 1, 0)
    ml_data['Cost_Value_Ratio'] = ml_data['Delivery_Cost_INR'] / (ml_data['Order_Value_INR'] + 1)
    
    # FIXED: Better churn definition using OR logic
    ml_data['Will_Churn'] = np.where(
        (ml_data['Rating_Num'] <= 2) |
        (ml_data['Wont_Recommend'] == 1) |
        (ml_data['Had_Quality_Issue'] == 1),
        1, 0
    )
    
    return ml_data

def suggest_prevention(row):
    """Recommend prevention steps for each customer"""
    suggestions = []
    
    if row['Rating'] <= 1:
        suggestions.append("🔴 URGENT: Send apology + Full refund + 20% discount coupon")
    elif row['Rating'] == 2:
        suggestions.append("⚠️ Send apology + Partial refund + 10% discount coupon")
    elif row['Rating'] == 3:
        suggestions.append("📧 Send thank you email + 5% discount coupon")
    
    if pd.notna(row['Quality_Issue']):
        if row['Quality_Issue'] == 'Major_Damage':
            suggestions.append("📦 Send replacement item free + ₹500 compensation")
        elif row['Quality_Issue'] == 'Minor_Damage':
            suggestions.append("📦 Send ₹500 compensation + replacement item")
        elif row['Quality_Issue'] == 'Wrong_Item':
            suggestions.append("📦 Send correct item + free return label")
        elif row['Quality_Issue'] == 'Incomplete':
            suggestions.append("📦 Send missing items immediately + apology")
    
    if row['Days_Delayed'] > 5:
        suggestions.append("⏰ URGENT: 50% discount + call customer today")
    elif row['Days_Delayed'] > 3:
        suggestions.append("⏰ Send apology + 50% discount on next order")
    elif row['Days_Delayed'] > 1:
        suggestions.append("⏰ Send apology + 25% discount on next order")
    
    if row['Would_Recommend'] == 'No':
        suggestions.append("☎️ Call customer directly - resolve issues")
    
    if row['Churn_Probability'] > 80:
        suggestions.append("🎯 CRITICAL: Assign dedicated account manager")
    elif row['Churn_Probability'] > 60:
        suggestions.append("🎯 HIGH: Follow-up email + special offer within 24 hours")
    elif row['Churn_Probability'] > 40:
        suggestions.append("🎯 MEDIUM: Send survey + special discount")
    
    if not suggestions:
        suggestions.append("✓ Customer satisfied - maintain relationship")
    
    return "\n".join(suggestions)

def calculate_business_metrics(final_df):
    """Calculate business impact metrics"""
    critical_at_risk = len(final_df[final_df['Risk_Level'] == '🔴 CRITICAL'])
    avg_order_value = final_df['Order_Value'].mean()
    potential_loss = critical_at_risk * avg_order_value * 0.3
    
    metrics = {
        'At-Risk Customers': critical_at_risk,
        'Average Order Value': f"₹{avg_order_value:.2f}",
        'Potential Revenue Loss': f"₹{potential_loss:,.0f}",
        'Intervention Cost (per customer)': "₹500-1000",
        'Expected ROI': f"{((potential_loss - (critical_at_risk * 750)) / (critical_at_risk * 750) * 100):.1f}%" if critical_at_risk > 0 else "0%"
    }
    return metrics
