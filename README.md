# Sales Data Analysis and Prediction

## 📊 Project Overview

This project is a comprehensive **Data Warehousing and Data Mining (DWM)** analysis of the Sample Superstore dataset, designed to extract meaningful business insights and predictive patterns from sales data. The project employs various machine learning algorithms and data mining techniques to understand customer behavior, product associations, and future sales trends.

**Project Type:** Academic Project (B.E. Level)  
**Domain:** Data Warehousing & Data Mining  
**Dataset:** Sample Superstore (9,994 records, 19 attributes)  
**Objective:** Extract actionable business intelligence through data mining and predictive analytics

---

## 📋 Dataset Description

### Sample Superstore Dataset
The dataset contains comprehensive sales information from a fictional superstore with the following key attributes:

| **Column** | **Description** | **Data Type** |
|------------|-----------------|---------------|
| `Row ID` | Unique identifier for each record | Integer |
| `Order ID` | Unique order identifier | String |
| `Order Date` | Date when the order was placed | Date |
| `Ship Date` | Date when the order was shipped | Date |
| `Ship Mode` | Shipping method (Standard, Express, etc.) | Categorical |
| `Customer ID` | Unique customer identifier | String |
| `Customer Name` | Name of the customer | String |
| `Segment` | Customer segment (Consumer, Corporate, Home Office) | Categorical |
| `Country/Region` | Country or region of the customer | Categorical |
| `City` | City of the customer | String |
| `State` | State of the customer | String |
| `Postal Code` | Postal code of the customer | String |
| `Region` | Geographic region (West, East, South, Central) | Categorical |
| `Product ID` | Unique product identifier | String |
| `Category` | Product category (Furniture, Office Supplies, Technology) | Categorical |
| `Sub-Category` | Product sub-category | Categorical |
| `Product Name` | Name of the product | String |
| `Sales` | Sales amount in currency | Float |
| `Quantity` | Quantity of items sold | Integer |
| `Discount` | Discount percentage applied | Float |
| `Profit` | Profit amount in currency | Float |

### Dataset Statistics
- **Total Records:** 9,994
- **Time Period:** 2014-2017
- **Geographic Coverage:** 49 US States
- **Product Categories:** 3 main categories with 17 sub-categories
- **Customer Segments:** 3 distinct segments

---

## 🛠️ Technologies and Libraries Used

### Core Technologies
- **Python 3.x** - Primary programming language
- **Streamlit** - Web application framework for interactive dashboards
- **Jupyter Notebook** - Interactive development environment

### Data Processing & Analysis
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning algorithms and preprocessing

### Machine Learning & Data Mining
- **K-Means Clustering** - Customer segmentation
- **Apriori Algorithm** - Association rule mining
- **Prophet** - Time series forecasting
- **Random Forest** - Regression and feature importance

### Visualization
- **Matplotlib** - Static plotting
- **Seaborn** - Statistical data visualization
- **Plotly** - Interactive visualizations
- **Streamlit** - Web-based dashboard

### Additional Libraries
- **mlxtend** - Association rule mining tools
- **joblib** - Model serialization
- **pickle** - Object serialization

---

## 🤖 Algorithms and Model Overview

### 1. K-Means Clustering
**Purpose:** Customer segmentation based on purchasing behavior

**Implementation:**
- **Features Used:** `total_sales`, `total_profit`, `total_qty`, `avg_discount`
- **Preprocessing:** StandardScaler for feature normalization
- **Clusters:** 4 customer segments
- **Output:** Customer clusters with behavioral patterns

**Business Value:**
- Identify high-value customers
- Segment customers by profitability
- Target marketing strategies

### 2. Apriori Algorithm
**Purpose:** Market basket analysis and product association rules

**Implementation:**
- **Input:** Transaction data (Order ID × Product Name matrix)
- **Parameters:** 
  - Minimum Support: 0.5%
  - Minimum Confidence: 20%
- **Output:** Frequent itemsets and association rules

**Business Value:**
- Product recommendation systems
- Cross-selling opportunities
- Inventory management insights

### 3. Prophet Forecasting
**Purpose:** Time series forecasting for sales prediction

**Implementation:**
- **Input:** Daily sales data
- **Features:** Yearly and weekly seasonality
- **Output:** Future sales predictions with confidence intervals

**Business Value:**
- Demand planning
- Resource allocation
- Strategic planning

### 4. Random Forest Regression
**Purpose:** Profit prediction and feature importance analysis

**Implementation:**
- **Features:** `Sales`, `Quantity`, `Discount`, `Category`, `Sub-Category`, `Region`
- **Target:** `Profit`
- **Preprocessing:** One-Hot Encoding for categorical variables
- **Output:** Profit predictions and feature importance rankings

**Business Value:**
- Profit optimization
- Feature impact analysis
- Business decision support

---

## 📈 Knowledge Extraction Summary

### Data Preprocessing
1. **Data Cleaning:**
   - Removed duplicate records
   - Handled missing values
   - Standardized column names

2. **Feature Engineering:**
   - Created time-based features (year, month, week, day)
   - Calculated profit margins
   - Computed shipping lag (Ship Date - Order Date)
   - Generated customer and product summary statistics

3. **Data Aggregation:**
   - Customer-level aggregations (total sales, profit, quantity)
   - Product-level aggregations
   - Daily time series data

### Insights Extracted
- **Customer Segmentation:** Identified distinct customer groups based on purchasing patterns
- **Product Associations:** Discovered which products are frequently bought together
- **Sales Trends:** Analyzed seasonal patterns and growth trends
- **Profit Drivers:** Identified key factors influencing profitability

---

## 📊 Results and Insights

### Customer Segmentation Results
The K-Means clustering identified 4 distinct customer segments:
- **High-Value Customers:** High sales, high profit, low discount
- **Bargain Hunters:** High sales, low profit, high discount
- **Occasional Buyers:** Low sales, low profit, moderate discount
- **Premium Customers:** Moderate sales, high profit, low discount

### Association Rules Discovered
- Product combinations frequently purchased together
- Cross-selling opportunities
- Market basket patterns

### Sales Forecasting
- Seasonal trends in sales data
- Future sales predictions with confidence intervals
- Growth trajectory analysis

### Profit Prediction
- Key factors affecting profitability
- Feature importance rankings
- Profit optimization recommendations

---

## 🚀 How to Run the Project

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Installation Steps

1. **Clone or Download the Project**
   ```bash
   # Navigate to project directory
   cd DWM_trial
   ```

2. **Install Required Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Data Preprocessing**
   ```bash
   python scripts/01_clean_and_prep.py
   ```

4. **Train Machine Learning Models**
   ```bash
   # Train clustering model
   python scripts/02_train_clustering.py
   
   # Train association rules model
   python scripts/03_train_apriori.py
   
   # Train forecasting model
   python scripts/04_train_forecast.py
   
   # Train profit prediction model
   python scripts/05_train_profit_regression.py
   ```

5. **Launch the Interactive Dashboard**
   ```bash
   streamlit run app.py
   ```

6. **Access the Dashboard**
   - Open your web browser
   - Navigate to `http://localhost:8501`
   - Explore the interactive visualizations and insights

### Project Structure
```
DWM_trial/
├── data/                           # Data files
│   ├── SampleSuperstore.csv       # Original dataset
│   ├── clean_superstore.csv       # Cleaned dataset
│   ├── customer_summary.csv       # Customer aggregations
│   ├── product_summary.csv        # Product aggregations
│   └── daily_sales.csv            # Time series data
├── models/                         # Trained models
│   ├── kmeans_customers.joblib    # Clustering model
│   ├── kmeans_scaler.joblib       # Scaler for clustering
│   ├── apriori_rules.pkl          # Association rules
│   ├── sales_forecast.joblib      # Forecasting model
│   └── profit_model.joblib        # Profit prediction model
├── scripts/                        # Training scripts
│   ├── 01_clean_and_prep.py       # Data preprocessing
│   ├── 02_train_clustering.py     # Clustering model
│   ├── 03_train_apriori.py        # Association rules
│   ├── 04_train_forecast.py       # Forecasting model
│   └── 05_train_profit_regression.py # Profit prediction
├── notebooks/                      # Jupyter notebooks
├── app.py                         # Streamlit dashboard
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

---

## 📱 Dashboard Features

The Streamlit dashboard provides:

### 📊 **Data Overview**
- Dataset statistics and summary
- Interactive data exploration
- Data quality metrics

### 🎯 **Customer Segmentation**
- Cluster visualization
- Customer behavior analysis
- Segment characteristics

### 🛒 **Market Basket Analysis**
- Association rules display
- Product recommendation insights
- Cross-selling opportunities

### 📈 **Sales Forecasting**
- Interactive time series plots
- Future sales predictions
- Seasonal trend analysis

### 💰 **Profit Analysis**
- Profit prediction interface
- Feature importance visualization
- Business insights

---

## 🎯 Business Applications

### For Management
- **Strategic Planning:** Use sales forecasts for resource allocation
- **Customer Targeting:** Leverage segmentation for marketing campaigns
- **Product Strategy:** Utilize association rules for product placement

### For Sales Teams
- **Cross-selling:** Identify products to recommend together
- **Customer Prioritization:** Focus on high-value customer segments
- **Performance Optimization:** Use profit predictions for pricing strategies

### For Operations
- **Inventory Management:** Plan stock based on sales forecasts
- **Supply Chain:** Optimize logistics using regional insights
- **Resource Allocation:** Distribute resources based on segment analysis

---

## 🔬 Technical Achievements

### Data Mining Techniques Applied
- **Clustering:** Unsupervised learning for customer segmentation
- **Association Rule Mining:** Discovering hidden product relationships
- **Time Series Analysis:** Forecasting future trends
- **Regression Analysis:** Predictive modeling for profit optimization

### Model Performance
- **Clustering:** Silhouette analysis for optimal cluster validation
- **Association Rules:** Support and confidence metrics for rule quality
- **Forecasting:** MAPE (Mean Absolute Percentage Error) for accuracy
- **Regression:** R² score and feature importance analysis

---

## 📚 Conclusion

This project successfully demonstrates the application of various data mining and machine learning techniques to extract meaningful business insights from sales data. The combination of clustering, association rule mining, time series forecasting, and regression analysis provides a comprehensive view of customer behavior, product relationships, and future trends.

### Key Achievements
- ✅ **Customer Segmentation:** Identified 4 distinct customer groups
- ✅ **Product Associations:** Discovered cross-selling opportunities
- ✅ **Sales Forecasting:** Built predictive models for future planning
- ✅ **Profit Optimization:** Identified key factors affecting profitability
- ✅ **Interactive Dashboard:** Created user-friendly visualization interface

### Future Enhancements
- Real-time data integration
- Advanced deep learning models
- A/B testing framework
- Mobile-responsive dashboard
- API development for external integrations

### Learning Outcomes
This project showcases practical application of:
- Data preprocessing and feature engineering
- Multiple machine learning algorithms
- Business intelligence extraction
- Interactive data visualization
- End-to-end data science pipeline

---

## 👥 Author Information

**Project Type:** Academic Project  
**Course:** Data Warehousing and Data Mining (DWM)  
**Institution:** [Your University Name]  
**Academic Year:** [Current Academic Year]  
**Student:** [Your Name]  
**Roll Number:** [Your Roll Number]

---

## 📄 License

This project is created for academic purposes as part of the Data Warehousing and Data Mining course curriculum.

---

*For any queries or suggestions regarding this project, please contact the author.*
