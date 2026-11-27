# AI-Augmented Data Science: Salary Prediction Audit & Customer Segmentation

An end-to-end Machine Learning portfolio project demonstrating both **Supervised Learning** (HR Salary Prediction with data hygiene and regression diagnostics) and **Unsupervised Learning** (E-Commerce Customer Segmentation with feature scaling, the Elbow Method, and K-Means clustering).

---

## Project Architecture

```text
ai_augmented_ml_project/
├── data/
│   ├── hr_salary_dirty.csv                  # Raw HR dataset (131 rows: duplicates, nulls, outliers)
│   ├── hr_salary_cleaned.csv                # Cleaned HR dataset (120 valid records)
│   ├── ecommerce_customers.csv              # 120 e-commerce customers (Age, Monthly Spend, Orders)
│   └── ecommerce_customers_segmented.csv    # Customers labeled with Cluster ID & Loyalty Group
├── src/
│   ├── part1_salary_prediction_audit.py     # Part 1: Cleaning, OLS Linear Regression, MAE/MSE/R², plots
│   └── part2_customer_segmentation.py       # Part 2: StandardScaler, Elbow Method, K-Means, Silhouette Score
├── notebooks/
│   └── Salary_Prediction_and_Customer_Segmentation.ipynb  # Combined interactive notebook
├── dashboard/
│   └── customer_segmentation_dashboard.html # Self-contained visual dashboard & interactive estimators
├── outputs/
│   ├── part1_salary_regression.png
│   ├── part1_residuals.png
│   ├── part1_audit_metrics.json
│   ├── part2_elbow_method.png
│   ├── part2_customer_clusters.png
│   └── part2_segmentation_metrics.json
├── requirements.txt
└── README.md
```

---

## Part 1: Predictive Analytics with Supervised Learning (Salary Prediction Audit)

### Implementation Pipeline
1. **Data Hygiene & Cleaning:**
   - Removed **7** exact duplicate records.
   - Imputed **4** missing values using column **medians** (robust against skew).
   - Eliminated **4** unrealistic domain/IQR outliers (e.g., negative experience, extreme salary typos).
   - Retained **120** clean records from 131 raw rows.
2. **Linear Regression Modeling ($Y = MX + C$):**
   - **Simple 1D Equation:** `Salary = 4,869.42 * Years_Experience + 40,939.09`
   - **Multi-Feature Model:** Predicts salary from `Years_Experience` (coef: `4,825.96`) and `Performance_Rating` (coef: `2,189.20`).
3. **Evaluation Metrics (80/20 Test Split):**

| Metric | Multi-Feature Model | Simple 1D Model |
| :--- | :---: | :---: |
| **MAE** | $4,876.35 | — |
| **MSE** | 78,333,109.82 | — |
| **RMSE** | $8,850.60 | — |
| **R² Score** | **0.8576** | **0.8412** |
| **15-Yr Candidate Prediction** | **$113,944.29** (at median rating 3.7) | **$113,980.32** |

---

## Part 2: Pattern Discovery with Unsupervised Clustering (Customer Segmentation)

### Implementation Pipeline
1. **Feature Scaling (`StandardScaler`):** Standardized `Age` (18–82) and `Monthly_Spend_USD` ($2,000–$20,000) to zero mean and unit variance so both features contribute equally to Euclidean distance.
2. **The Elbow Method:** Evaluated Inertia across $K = 1..10$. Inertia drops sharply from `240.0` ($K=1$) to `12.86` ($K=4$), flattening thereafter—confirming **$K = 4$** optimal clusters.
3. **K-Means Clustering & Silhouette Score:** Achieved a **Silhouette Score of 0.7737**, indicating well-separated, cohesive customer segments.

### Discovered Loyalty Segments (120 Customers)

| Cluster | Loyalty Group | Customers | Avg Age | Avg Monthly Spend | Avg Monthly Orders |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **Young Budget Shoppers** | 30 | 24.6 | $2,770.46 | 4.0 |
| 1 | **Affluent Senior VIPs** | 30 | 63.0 | $16,694.91 | 18.3 |
| 2 | **Young High-Spenders** | 30 | 29.2 | $14,840.11 | 16.4 |
| 3 | **Core Mid-Tier Loyalists** | 30 | 54.7 | $6,125.52 | 8.6 |

### New Customer Classification
- **Input:** Age = `25`, Monthly Spend = `$2,500.00`
- **Predicted Segment:** Cluster 0 — **Young Budget Shoppers**

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Part 1: Salary Prediction Audit
python src/part1_salary_prediction_audit.py

# 3. Run Part 2: Customer Segmentation
python src/part2_customer_segmentation.py
```

Open `dashboard/customer_segmentation_dashboard.html` in any browser to explore the interactive visual dashboard.
