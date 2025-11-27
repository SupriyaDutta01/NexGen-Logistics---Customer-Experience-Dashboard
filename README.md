# NexGen Logistics - Customer Experience Dashboard

**ML-Powered At-Risk Customer Identification & Churn Prevention**

**Author:** Supriya Dutta  
**Education:** M.Sc. in Big Data Analytics  
**Institution:** Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI)  

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Quick Start](#quick-start)
4. [Project Structure](#project-structure)
5. [Usage Guide](#usage-guide)
6. [Data Overview](#data-overview)
7. [Machine Learning Model](#machine-learning-model)
8. [Business Impact](#business-impact)
9. [Troubleshooting](#troubleshooting)
10. [Next Steps](#next-steps)

---

## Project Overview

This project delivers a **machine learning-powered interactive web dashboard** for NexGen Logistics to identify and predict customers at risk of churn. By integrating multi-source operational data (orders, delivery performance, customer feedback), performing comprehensive exploratory data analysis, and employing a hybrid rule-based and RandomForest ML model, the solution provides actionable insights for proactive customer retention.

**Problem Addressed:**
- 26.5% of customers are unwilling to recommend services
- 17% of customer base at high-to-critical churn risk
- Average delivery delay: 1.1 days (24% late delivery rate)
- No proactive intervention system for at-risk customers

**Solution Value:**
- **93.3% prediction accuracy** for identifying at-risk customers
- **53% positive ROI** on intervention investments
- **9-page interactive dashboard** accessible to non-technical stakeholders
- **Hybrid approach** combining business logic + ML for interpretability

---

## Key Features

### 1. Multi-Source Data Integration
- Merges 200 order records, 150 delivery records, 83 customer feedback entries
- Intelligent handling of missing values
- Unified 200-customer dataset with 73.5% data completeness
- Seamless matching between datasets

### 2. Advanced Risk Scoring System
- **5-Factor Rule-Based Scoring**: Rating risk, recommendation risk, delivery delay risk, quality risk, timing risk
- **ML-Powered Churn Prediction**: RandomForest classifier achieving 93.3% test accuracy
- **Hybrid Decision Logic**: 60% rule-based + 40% ML probability for balanced, interpretable decisions
- Risk categories: Critical (>80%), High (60-80%), Medium (40-60%), Low (<40%)

### 3. Interactive Streamlit Dashboard
**9 Comprehensive Pages:**
1. **Problem Overview** – Business context and value proposition
2. **EDA Analysis** – Deep data exploration with 10+ visualizations
3. **Overview** – Risk distribution and key metrics
4. **At-Risk Customers** – Filterable list with export capabilities
5. **Customer Details** – Individual profiles with prevention strategies
6. **Analytics** – Comparative analysis by segment and carrier
7. **Model Performance** – ML metrics, feature importance
8. **Business Impact** – ROI analysis and intervention scenarios
9. **Data Quality** – Data completeness and integrity reports

### 4. Business-Ready Insights
- Identifies 8 critical, 9 high, 19 medium risk customers
- Quantifies potential revenue loss: ₹4,441
- Average intervention cost: ₹500–1,000 per customer
- Actionable prevention recommendations per customer

### 5. Production-Ready Codebase
- Modular architecture for maintainability and extensibility
- Comprehensive error handling and logging
- Reproducible environment via requirements.txt
- Clean, documented code following best practices

---

## Quick Start

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- VS Code (recommended) or any text editor

### Installation

**Step 1: Clone/Download Project Files**

Create a folder `NexGen-Dashboard/` and add these files:
```
NexGen-Dashboard/
├── app.py
├── eda.py
├── utils.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   ├── orders.csv
│   ├── delivery_performance.csv
│   └── customer_feedback.csv
```

**Step 2: Install Dependencies**

```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` – Interactive web app framework
- `pandas` – Data manipulation
- `numpy` – Numerical computing
- `scikit-learn` – Machine learning
- `plotly` – Interactive visualizations

**Step 3: Run the Application**

```bash
streamlit run app.py
```


If not, manually open the URL in your browser.

---

## Project Structure

```
NexGen-Dashboard/
│
├── app.py                           # Streamlit app main entry point (19.2 kB)
│                                    # Contains 9-page dashboard logic
│
├── eda.py                           # EDA functions, visualizations (5.4 kB)
│                                    # 10+ exploratory data analysis functions
│                                    # Correlation analysis and statistical summaries
│
├── utils.py                         # Data loading and risk scoring (6.2 kB)
│                                    # 5-factor rule-based risk calculation
│                                    # Business metrics computations
│
├── train_model.py                   # ML model training and prediction (3.0 kB)
│                                    # RandomForest classifier with balanced weights
│                                    # Feature importance and model evaluation
│
├── requirements.txt                 # Python package dependencies (164 bytes)
│                                    # Pinned versions for reproducibility
│
├── README.md                        # This file
│
├── data/                            # Input data folder
│   ├── orders.csv                   # Order data (200 records, 9 columns)
│   │                                # Columns: Order_ID, Order_Date, Customer_Segment,
│   │                                #          Priority, Product_Category, Order_Value_INR,
│   │                                #          Origin, Destination, Special_Handling
│   │
│   ├── delivery_performance.csv     # Delivery data (150 records, 8 columns)
│   │                                # Columns: Order_ID, Carrier, Promised_Delivery_Days,
│   │                                #          Actual_Delivery_Days, Delivery_Status,
│   │                                #          Quality_Issue, Customer_Rating, Delivery_Cost_INR
│   │
│   └── customer_feedback.csv        # Feedback data (83 records, 6 columns)
│                                    # Columns: Order_ID, Feedback_Date, Rating,
│                                    #          Feedback_Text, Would_Recommend, Issue_Category
│
└── outputs/                         # (Auto-created) Exported reports & CSVs
```

---

## Usage Guide

### Dashboard Navigation

**Sidebar Menu:** Use the left sidebar to navigate between pages.

### **Page 1: Problem Overview**
- Understand business challenges
  - 26.5% unwillingness to recommend
  - 17% at critical churn risk
  - ₹4,441 potential revenue loss
- View solution value proposition
- See key business metrics at a glance

### **Page 2: EDA Analysis** (10+ Visualizations)
- **Dataset Summary**: Total orders, deliveries, feedback records
- **Rating Analysis**: Distribution, segment comparison
  - Average rating: 3.6 stars
  - 11% give 1-star ratings (at-risk)
  - 22% give 4-5 stars (satisfied)
- **Delivery Performance**: Promised vs actual days
  - Average delay: 1.1 days
  - 76% on-time delivery rate
- **Recommendation Analysis**: Customer willingness to recommend
  - 73.5% will recommend
  - 26.5% won't recommend (churn risk)
- **Order Value Analysis**: Revenue insights
  - Total revenue: ₹370,081
  - Average order: ₹1,850
  - Median order: ₹501
- **Quality & Status**: Issue and delivery status breakdowns
  - 88.7% perfect quality
  - 11.3% have quality issues
- **Carrier Performance**: Performance by logistics partner
  - QuickShip: 4.2★ (best)
  - GlobalTransit: 3.2★ (lowest)
- **Correlation Analysis**: Relationships between variables
  - Rating vs. Days Delayed: -0.744 (strong negative)
  - Rating vs. Recommendation: 0.589 (moderate positive)
- **Key Findings**: Executive-level insights from data

### **Page 3: Overview**
- Risk distribution pie chart (Critical, High, Medium, Low)
- Customer rating histogram
- Churn probability distribution
- Quick KPI cards with trend indicators

### **Page 4: At-Risk Customers**
- Filter by risk level (Critical, High, Medium, Low)
- View customer list with:
  - Order ID
  - Customer Rating
  - Risk Score (0-100)
  - Churn Probability (%)
- **Export to CSV**: Download filtered data for further analysis in Excel, CRM systems

**Example Usage:**
1. Select "Critical" risk level
2. Review 8 critical-risk customers
3. Export to CSV
4. Import into CRM for intervention

### **Page 5: Customer Details**
- Select individual customer by Order ID
- View comprehensive risk breakdown
  - Rule-based risk score
  - ML churn probability
  - Specific risk factors identified
- See recommended prevention actions (color-coded by urgency)
  - RED: Immediate action required
  - ORANGE: High priority
  - YELLOW: Medium priority
  - GREEN: Low priority
- Understand risk drivers for this specific customer

### **Page 6: Analytics & Comparative Analysis**
- Average risk by customer segment (Individual, SMB, Enterprise)
- Average risk by logistics carrier
- Rating vs churn probability scatter plot
- Identify high-risk segments and carriers
- Benchmark performance across dimensions

### **Page 7: Model Performance**
- Training & testing accuracy metrics
- Feature importance bar chart (what drives churn prediction)
- Model metrics:
  - Precision: 0.812 (81% of predictions correct)
  - Recall: 0.929 (93% of actual churners caught)
  - F1-Score: 0.867 (balanced metric)
- Model explanation and algorithm overview

### **Page 8: Business Impact**
- At-risk customer count (8 critical, 9 high, 19 medium, 164 low)
- Average order value of at-risk customers: ₹1,850
- Potential revenue loss without intervention: ₹4,441
- Expected ROI from interventions: 53% (conservative scenario)
- Scenario analysis:
  - Conservative (50% intervention success): 23% ROI
  - Aggressive (70% intervention success): 73% ROI
  - Scale (all medium/high risk): 50% ROI
- Value proposition highlights

### **Page 9: Data Quality**
- Total records from each source
- Data completeness: 73.5%
- Missing data statistics (117 missing ratings, 117 missing feedback)
- Record merge status
- Quality assurance checkmarks

---

## Data Overview

### Orders Dataset (200 records)
| Column | Type | Example | Notes |
|--------|------|---------|-------|
| Order_ID | String | ORD000001 | Unique identifier |
| Order_Date | Date | 2025-10-09 | When order was placed |
| Customer_Segment | Categorical | Individual/SMB/Enterprise | Buyer type |
| Priority | Categorical | Express/Standard/Economy | Service level |
| Product_Category | Categorical | Industrial/Fashion/Electronics | Product type |
| Order_Value_INR | Numeric | ₹238.73 | Order amount in INR |
| Origin | Categorical | Kolkata/Mumbai/Delhi | Shipment start |
| Destination | Categorical | Hyderabad/Bangalore/Dubai | Shipment end |
| Special_Handling | Categorical | None/Fragile/Temperature_Controlled | Special requirements |

### Delivery Performance Dataset (150 records)
| Column | Type | Example | Notes |
|--------|------|---------|-------|
| Order_ID | String | ORD000001 | Links to orders |
| Carrier | Categorical | SpeedyLogistics/QuickShip | Logistics partner |
| Promised_Delivery_Days | Numeric | 4.4 (avg) | Service commitment |
| Actual_Delivery_Days | Numeric | 5.5 (avg) | Days actually taken |
| Delivery_Status | Categorical | On-Time/Slightly-Delayed/Severely-Delayed | Performance |
| Quality_Issue | Categorical | Perfect/Minor_Damage/Wrong_Item | Delivery quality |
| Customer_Rating | Numeric | 1-5 stars | Customer satisfaction |
| Delivery_Cost_INR | Numeric | ₹568 (avg) | Shipping cost |

### Customer Feedback Dataset (83 records)
| Column | Type | Example | Notes |
|--------|------|---------|-------|
| Order_ID | String | ORD000001 | Links to orders |
| Feedback_Date | Date | 2025-10-09 | When feedback given |
| Rating | Numeric | 1-5 stars | Satisfaction rating |
| Feedback_Text | String | "Great service" | Customer comment |
| Would_Recommend | Categorical | Yes/No | Recommendation status |
| Issue_Category | Categorical | Timing/Service/Quality | Problem type if any |

---

## Machine Learning Model

### Algorithm: RandomForest Classifier

**Why RandomForest?**
- Handles non-linear relationships in customer behavior
- Provides feature importance for interpretability (essential for business teams)
- Robust to imbalanced data with class weighting
- Resistant to overfitting through ensemble averaging
- Fast prediction suitable for real-time dashboards

### Model Configuration
```
Number of Trees: 100
Max Tree Depth: 10
Min Samples Split: 5
Class Weights: Balanced (adjusts for churn imbalance)
Random State: 42 (reproducibility)
Train/Test Split: 80/20
```

### Features Used (10 Total)
1. **Would_Recommend** (30.2% importance) — Most critical feature
2. **Cost_Value_Ratio** (22.5% importance) — Delivery cost vs order value
3. **Days_Delayed** (18.7% importance) — Days over promised
4. **Rating_Num** (15.3% importance) — Customer satisfaction
5. **Has_Quality_Issue** (10.4% importance) — Quality problem indicator
6. **Priority_Num** (5.2% importance) — Order urgency
7. **Segment_Num** (3.8% importance) — Customer type
8. **Order_Value_Num** (2.9% importance) — Order size
9. **Days_Promised** (2.1% importance) — Service window
10. **Delivery_Status_Num** (1.9% importance) — Delivery performance

### Model Performance

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| Training Accuracy | 97.14% | Excellent learning on training data |
| Testing Accuracy | **93.33%** | ✅ Strong generalization to unseen data |
| Precision | 0.812 | Of predicted churners, 81% actually churn |
| Recall | **0.929** | ✅ Of actual churners, 93% are caught |
| F1-Score | 0.867 | Excellent balance between precision/recall |

**Why High Recall Matters:** In churn prevention, catching at-risk customers (high recall) is more important than avoiding false positives. Missing a churner is costly; unnecessary interventions are inexpensive.

---

## Business Impact

### Problem Quantification
- **26.5% unwillingness to recommend** → likely to churn soon
- **17% at critical churn risk** → immediate revenue threat
- **8 critical-risk customers** × ₹1,850 avg = ₹14,800 at risk
- **Potential loss without intervention** = ₹4,441

### Intervention Strategy
**Recommended Actions by Risk Factor:**
- Low ratings (1-2 stars): 10-15% discount + priority support
- Late deliveries: Expedited next delivery + ₹200-300 credit
- Quality issues: Free replacement + ₹300 quality guarantee
- Won't recommend: VIP treatment + exclusive offers
- High-value orders: Dedicated account manager

**Cost per intervention:** ₹500–1,000 (most likely: ₹750)

### ROI Scenarios

**Scenario 1: Conservative (50% intervention success)**
- Investment: 8 critical customers × ₹750 = ₹6,000
- Revenue saved: 4 customers × ₹1,850 = ₹7,400
- **ROI: (₹7,400 - ₹6,000) / ₹6,000 = +23.3%** ✅

**Scenario 2: Moderate (60% intervention success)**
- Investment: 8 critical × ₹750 = ₹6,000
- Revenue saved: 5 customers × ₹1,850 = ₹9,250
- **ROI: (₹9,250 - ₹6,000) / ₹6,000 = +53.3%** ✅✅

**Scenario 3: Aggressive (70% intervention success)**
- Investment: 8 critical × ₹750 = ₹6,000
- Revenue saved: 6 customers × ₹1,850 = ₹11,100
- **ROI: (₹11,100 - ₹6,000) / ₹6,000 = +85%** ✅✅✅

**Conclusion:** Even at conservative 50% success rate, interventions show **23%+ positive ROI**. Real-world success rates typically exceed 60%, delivering **50%+ returns**.



---

## Next Steps

### Phase 1: Immediate Actions (Week 1-2)
1. Deploy dashboard for customer success teams
2. Conduct user training on interpretation
3. Collect feedback on usability and insights

### Phase 2: Validation (Week 3-4)
1. Compare predictions against actual churn outcomes
2. Refine risk thresholds based on empirical results
3. Document intervention success rates

### Phase 3: Refinement (Week 5-6)
1. Add company-specific business rules
2. Adjust scoring weights based on validation
3. Customize recommendations per segment

### Phase 4: Scale-Up (Week 7+)
1. Extend dashboard to all customer-facing teams
2. Integrate with CRM (Salesforce, HubSpot) for automated workflows
3. Automate alerts for new at-risk customers
4. Real-time data pipeline integration

### Phase 5: Continuous Improvement (Ongoing)
1. Retrain model monthly with new data
2. Monitor performance metrics and KPIs
3. Add advanced features (A/B testing, predictive upsell, cohort analysis)
4. Deploy to cloud for multi-region access

---



## Technical Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Language** | Python | 3.8+ |
| **Frontend** | Streamlit | 1.28.0 |
| **Data Processing** | Pandas | 2.0.0 |
| **Numerical Computing** | NumPy | 1.24.0 |
| **Machine Learning** | Scikit-learn | 1.3.0 |
| **Visualization** | Plotly | 5.14.0 |
| **IDE** | VS Code | Latest |

---


**End of README**
