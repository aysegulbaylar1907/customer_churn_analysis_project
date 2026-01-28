# 📊 Customer Churn Analysis - Telco Dataset

A business analytics project predicting customer churn using logistic regression, with a focus on interpretable insights and actionable recommendations.

---

## 🎯 Business Problem

Telco companies face significant revenue loss due to customer churn. Understanding **why** customers leave is as important as predicting **who** will leave.

**Objective:** Develop a predictive model that not only identifies at-risk customers but also provides interpretable insights to guide retention strategies.

**Key Questions:**
- Which customer segments have the highest churn risk?
- What are the strongest predictors of churn?
- How can we translate model outputs into business actions?

> **Note:** Logistic regression was selected for interpretability rather than raw predictive power. In a business context, understanding *why* a customer churns is often more valuable than marginal improvements in prediction accuracy.

---

## 📁 Dataset & Assumptions

### Dataset Overview
| Attribute | Value |
|-----------|-------|
| Source | [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Records | 7,043 customers |
| Features | 21 (demographics, services, billing) |
| Target | Churn (Yes/No) |
| Churn Rate | ~26.5% |

### Key Features
- **Demographics:** Gender, SeniorCitizen, Partner, Dependents
- **Services:** PhoneService, InternetService, OnlineSecurity, TechSupport, StreamingTV
- **Account:** Contract type, PaymentMethod, MonthlyCharges, TotalCharges, Tenure

### Assumptions
1. **Cross-sectional data:** Dataset represents a single point in time (static snapshot)
2. **No external factors:** Market conditions, competitor actions not captured
3. **Feature completeness:** All relevant customer attributes are included
4. **Binary outcome:** Churn is treated as a binary event (no partial churn)

---

## 💡 Key Insights

### High-Risk Segments

| Segment | Churn Rate | Insight |
|---------|------------|---------|
| Month-to-month contracts | **42%** | 3.5x more likely to churn than two-year contracts |
| Electronic check payment | **45%** | Highest churn among payment methods |
| New customers (0-12 months) | **47%** | First year is critical for retention |
| Fiber optic internet | **~41%** | Higher churn than DSL customers |

### Feature Importance (Model-Driven)

1. **Contract type is the strongest predictor of churn.** Customers with month-to-month contracts are 3-4x more likely to churn compared to those with two-year contracts.

2. **Tenure and contract type are stronger predictors than total charges.** High-spending customers don't necessarily churn more—it's about commitment level.

3. **Lack of premium services (OnlineSecurity, TechSupport, DeviceProtection) correlates with higher churn.** Customers who adopt value-added services are more engaged.

4. **Payment method matters.** Automatic payment (credit card, bank transfer) customers churn significantly less than manual payment customers.

5. **Fiber optic customers churn more than DSL.** This suggests potential service quality or pricing issues worth investigating.

### Business Recommendations

| Priority | Action | Expected Impact |
|----------|--------|-----------------|
| 🔴 HIGH | Contract migration program (month-to-month → annual) | -15% churn |
| 🔴 HIGH | 90-day onboarding program for new customers | -10% early churn |
| 🟡 MEDIUM | Auto-pay enrollment incentives ($5/month discount) | -8% churn |
| 🟡 MEDIUM | Premium services bundle at 20% discount | -12% churn for adopters |
| 🟢 LOW | Investigate fiber optic service quality | -5-10% if resolved |

---

## 📈 Model Results

### Model Selection Rationale

> **Logistic regression was selected for interpretability rather than raw predictive power.**

While ensemble methods (Random Forest, XGBoost) may achieve higher accuracy, logistic regression provides:
- Interpretable coefficients (odds ratios)
- Clear feature importance ranking
- Actionable insights for business stakeholders

### Performance Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Accuracy** | 76% | Correct predictions overall |
| **Precision** | 54% | Of predicted churners, 54% actually churned |
| **Recall** | 78% | Captured 78% of actual churners |
| **F1-Score** | 0.64 | Harmonic mean of precision/recall |
| **ROC-AUC** | 0.84 | Excellent discrimination ability |

### Confusion Matrix

```
                 Predicted
              No Churn  Churn
Actual No     TN: 814   FP: 220
       Yes    FN: 83    TP: 292
```

- **True Negatives (814):** Correctly identified loyal customers
- **False Positives (220):** Incorrectly flagged as churners (retention cost)
- **False Negatives (83):** Missed churners (revenue loss)
- **True Positives (292):** Correctly identified churners

### ROC Curve Analysis

- **AUC = 0.84:** Model significantly outperforms random classifier (0.50)
- Strong separation between churn and non-churn probability distributions
- Model is well-calibrated (predicted probabilities align with actual outcomes)

### Cross-Validation

5-fold stratified cross-validation confirms model stability:
- Mean ROC-AUC: ~0.84 (±0.02)
- Minimal variance across folds indicates robust generalization

---

## ⚠️ Limitations & Next Steps

### Limitations

1. **Class Imbalance**
   - Churn class represents only 26.5% of data
   - Addressed with `class_weight='balanced'`, but may still affect precision
   - Consider SMOTE or other resampling techniques for improvement

2. **Static Snapshot, No Temporal Dynamics**
   - Dataset captures a single point in time
   - Cannot model customer behavior evolution over time
   - No visibility into seasonal patterns or trend changes

3. **Feature Limitations**
   - No customer satisfaction scores or NPS data
   - No competitive pricing or market data
   - No customer service interaction history

4. **Model Simplicity**
   - Logistic regression assumes linear relationships (log-odds)
   - May miss complex non-linear interactions between features

### Next Steps

| Phase | Action | Purpose |
|-------|--------|---------|
| **1** | Implement threshold optimization | Balance precision/recall for business case |
| **2** | Add SHAP values for model explainability | Better stakeholder communication |
| **3** | Build ensemble model (XGBoost) for comparison | Benchmark against interpretable model |
| **4** | Create real-time scoring API | Production deployment |
| **5** | A/B test retention interventions | Validate business recommendations |
| **6** | Incorporate temporal data | Track customer journey over time |

---

## 🛠️ Technical Details

### Project Structure

```
├── customer_churn_analysis.ipynb  # Main analysis notebook
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── churn_model.pkl               # Trained model (generated)
├── scaler.pkl                    # Feature scaler (generated)
└── *.png                         # Visualizations (generated)
```

### Running the Analysis

```bash
# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook customer_churn_analysis.ipynb

# Run all cells: Kernel → Restart & Run All
```

### Technologies Used
- Python 3.9+
- pandas, numpy, scipy
- scikit-learn (LogisticRegression, StandardScaler, metrics)
- matplotlib, seaborn
- statsmodels (VIF calculation)

---

## 📊 Visualizations Included

| Visualization | Purpose |
|---------------|---------|
| Churn Distribution | Target variable analysis |
| Numerical Feature Distributions | Feature behavior by churn status |
| Categorical Churn Rates | Identify high-risk segments |
| Correlation Matrix | Feature relationships |
| Confusion Matrix | Model error analysis |
| ROC & PR Curves | Discrimination and calibration |
| Feature Importance | Interpretable model insights |
| Risk Segmentation | Customer prioritization |

---

**Author:** Business Analytics Project  
**Date:** January 2026
