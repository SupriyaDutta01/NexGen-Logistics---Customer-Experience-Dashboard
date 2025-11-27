import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

def train_churn_model(ml_data):
    """Train RandomForest model with class weight balancing - FIXED VERSION"""
    
    feature_cols = [
        'Days_Delayed', 'Had_Quality_Issue', 'Delivery_Status_Num',
        'Segment_Num', 'Priority_Num', 'Rating_Num', 'Order_Value',
        'Wont_Recommend', 'Cost_Value_Ratio'
    ]
    
    X = ml_data[feature_cols].fillna(0)
    y = ml_data['Will_Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # FIX: Balance class weights - THIS IS THE KEY FIX!
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight=class_weight_dict,  # ← IMPORTANT!
        min_samples_leaf=5,
        min_samples_split=10
    )
    model.fit(X_train, y_train)
    
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    
    # Get predictions
    y_pred = model.predict(X_test)
    
    # Get report safely
    try:
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    except:
        report = {'0': {'precision': 0, 'recall': 0, 'f1-score': 0},
                  '1': {'precision': 0, 'recall': 0, 'f1-score': 0}}
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    return model, feature_cols, train_acc, test_acc, report, feature_importance

def predict_churn(model, ml_data, feature_cols):
    """Predict churn probability for all customers"""
    X = ml_data[feature_cols].fillna(0)
    churn_probs = model.predict_proba(X)[:, 1]
    ml_data['Churn_Probability'] = churn_probs * 100
    return ml_data

def create_final_dataframe(risk_df, ml_data, merged):
    """Create final dataframe with all information"""
    final_df = risk_df.copy()
    final_df['Churn_Probability'] = ml_data['Churn_Probability'].values
    final_df['Quality_Issue'] = merged['Quality_Issue'].values
    final_df['Would_Recommend'] = merged['Would_Recommend'].values
    final_df['Days_Delayed'] = merged['Days_Delayed'].values
    final_df['Order_Value'] = merged['Order_Value_INR'].values
    final_df['Carrier'] = merged['Carrier'].values
    
    final_df['Combined_Risk'] = (
        (final_df['Risk_Score'] / 200 * 100 * 0.6) +
        (final_df['Churn_Probability'] * 0.4)
    )
    final_df = final_df.sort_values('Combined_Risk', ascending=False)
    
    return final_df
