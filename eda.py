import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def load_and_explore():
    """Load data and perform EDA"""
    orders = pd.read_csv('data/orders.csv')
    delivery = pd.read_csv('data/delivery_performance.csv')
    feedback = pd.read_csv('data/customer_feedback.csv')
    
    merged = orders.merge(delivery, on='Order_ID', how='left')
    merged = merged.merge(feedback, on='Order_ID', how='left')
    
    return merged, orders, delivery, feedback

def get_eda_report(merged, orders, delivery, feedback):
    """Generate comprehensive EDA report"""
    
    report = {
        'total_orders': len(orders),
        'total_deliveries': len(delivery),
        'total_feedback': len(feedback),
        'merged_records': len(merged),
        'missing_rating': merged['Rating'].isna().sum(),
        'missing_feedback': merged['Feedback_Text'].isna().sum(),
        'avg_rating': merged['Rating'].mean(),
        'median_rating': merged['Rating'].median(),
        'std_rating': merged['Rating'].std(),
        'min_rating': merged['Rating'].min(),
        'max_rating': merged['Rating'].max(),
        'avg_promised_days': merged['Promised_Delivery_Days'].mean(),
        'avg_actual_days': merged['Actual_Delivery_Days'].mean(),
        'avg_delay': (merged['Actual_Delivery_Days'] - merged['Promised_Delivery_Days']).mean(),
        'wont_recommend_count': (merged['Would_Recommend'] == 'No').sum(),
        'wont_recommend_pct': (merged['Would_Recommend'] == 'No').sum() / len(merged) * 100,
        'avg_order_value': merged['Order_Value_INR'].mean(),
        'median_order_value': merged['Order_Value_INR'].median(),
        'total_order_value': merged['Order_Value_INR'].sum(),
        'segments': merged['Customer_Segment'].value_counts().to_dict(),
        'carriers': merged['Carrier'].value_counts().to_dict(),
        'priorities': merged['Priority'].value_counts().to_dict(),
        'quality_issues': merged['Quality_Issue'].value_counts().to_dict(),
        'delivery_status': merged['Delivery_Status'].value_counts().to_dict(),
    }
    
    return report

def create_eda_visualizations(merged):
    """Create EDA visualizations"""
    
    viz = {}
    
    merged['Days_Delayed'] = merged['Actual_Delivery_Days'] - merged['Promised_Delivery_Days']
    
    viz['rating_dist'] = px.histogram(
        merged, x='Rating', nbins=5,
        title='Distribution of Customer Ratings',
        labels={'Rating': 'Rating (Stars)', 'count': 'Number of Orders'}
    )
    
    viz['delay_dist'] = px.histogram(
        merged, x='Days_Delayed', nbins=20,
        title='Distribution of Delivery Delays (Days)',
        labels={'Days_Delayed': 'Days Delayed', 'count': 'Number of Orders'}
    )
    
    viz['order_value_dist'] = px.histogram(
        merged, x='Order_Value_INR', nbins=20,
        title='Distribution of Order Values (₹)',
        labels={'Order_Value_INR': 'Order Value', 'count': 'Number of Orders'}
    )
    
    viz['rating_segment'] = px.box(
        merged, x='Customer_Segment', y='Rating',
        title='Customer Rating by Segment',
        labels={'Customer_Segment': 'Customer Type', 'Rating': 'Rating'}
    )
    
    viz['carrier_rating'] = px.bar(
        merged.groupby('Carrier')['Rating'].mean().reset_index(),
        x='Carrier', y='Rating',
        title='Average Rating by Carrier',
        labels={'Carrier': 'Carrier Name', 'Rating': 'Average Rating'}
    )
    
    quality_counts = merged['Quality_Issue'].value_counts()
    viz['quality_issues'] = px.pie(
        values=quality_counts.values, names=quality_counts.index,
        title='Distribution of Quality Issues'
    )
    
    delivery_counts = merged['Delivery_Status'].value_counts()
    viz['delivery_status'] = px.pie(
        values=delivery_counts.values, names=delivery_counts.index,
        title='Distribution of Delivery Status'
    )
    
    viz['value_rating_scatter'] = px.scatter(
        merged, x='Order_Value_INR', y='Rating',
        color='Customer_Segment',
        title='Order Value vs Customer Rating',
        labels={'Order_Value_INR': 'Order Value (₹)', 'Rating': 'Rating'}
    )
    
    recommend_counts = merged['Would_Recommend'].value_counts()
    viz['recommend'] = px.pie(
        values=recommend_counts.values, names=recommend_counts.index,
        title='Would Customers Recommend?',
        color_discrete_map={'Yes': '#00aa00', 'No': '#ff0000'}
    )
    
    viz['promised_vs_actual'] = px.scatter(
        merged, x='Promised_Delivery_Days', y='Actual_Delivery_Days',
        title='Promised vs Actual Delivery Days',
        labels={'Promised_Delivery_Days': 'Promised Days', 'Actual_Delivery_Days': 'Actual Days'}
    )
    
    return viz

def get_correlations(merged):
    """Get correlation analysis"""
    
    numeric_data = merged.copy()
    numeric_data['Rating_Num'] = numeric_data['Rating']
    numeric_data['Days_Delayed'] = numeric_data['Actual_Delivery_Days'] - numeric_data['Promised_Delivery_Days']
    numeric_data['Order_Value_Num'] = numeric_data['Order_Value_INR']
    numeric_data['Delivery_Cost_Num'] = numeric_data['Delivery_Cost_INR']
    
    numeric_cols = ['Rating_Num', 'Days_Delayed', 'Order_Value_Num', 'Delivery_Cost_Num',
                    'Promised_Delivery_Days', 'Actual_Delivery_Days']
    
    correlation = numeric_data[numeric_cols].corr()
    
    return correlation
