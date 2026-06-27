# 📊 Executive Project Report: Credit Card Fraud Detection

## 1. Executive Summary

This project successfully implemented an end-to-end machine learning pipeline to detect fraudulent credit card transactions. Operating on a highly imbalanced dataset (only 0.17% of transactions are fraudulent), we developed a robust **XGBoost classification model** that effectively identifies fraud while keeping false alarms to a manageable minimum. 

By leveraging **SMOTE-Tomek** resampling techniques, extensive feature engineering, and optimizing for **Precision-Recall AUC (PR-AUC)**, the final model provides significant financial protection capabilities suitable for a production banking environment.

---

## 2. Data Insights & Exploratory Analysis

Extensive Exploratory Data Analysis (EDA) yielded several critical insights into fraudulent behavior:

1. **Temporal Exploitation**: While absolute transaction volumes drop significantly during the night (2:00 AM – 6:00 AM), the *rate* of fraud peaks during these hours. Fraudsters appear to exploit periods where automated systems or human monitoring might be less rigorous.
2. **Amount Distribution**: Fraudulent amounts are notably bimodal. Fraudsters frequently execute "micro-transactions" ($1 - $10) to test card validity before attempting massive extractions. 
3. **Feature Separability**: The anonymized PCA features, particularly `V14`, `V12`, `V10`, and `V4`, showed significant divergence between legitimate and fraudulent distributions. The non-normal, heavy-tailed nature of the fraud class in these features strongly suggested that tree-based algorithms would outperform linear models.

---

## 3. Methodology & Engineering

### Data Preprocessing
- **Outlier Handling**: Instead of deleting outliers (which could erase legitimate fraud cases), transaction amounts were capped at the 99th percentile using IQR bounds.
- **Scaling**: A `RobustScaler` was applied to the `Time` and `Amount` features, ensuring that the heavy-tailed distribution of legitimate transaction amounts didn't skew the model weights.

### Feature Engineering
Seven new features were engineered to provide the models with deeper context:
- `Hour_Sin` & `Hour_Cos`: Cyclic encodings of the transaction time to preserve the continuity between 11:59 PM and 12:01 AM.
- `Amount_Bin`: Categorized amounts into Micro, Small, Medium, Large, and Extra Large.
- `V_Magnitude`: An L2 norm (magnitude) of the top most predictive PCA features, acting as an overall "anomaly intensity" score.
- `Interaction Terms`: Products of highly correlated features (e.g., `V14 * V12`).

### Modeling Strategy
Because the data was severely imbalanced (577 legitimate transactions for every 1 fraudulent one), standard accuracy was discarded. A model predicting "Legitimate" 100% of the time would achieve 99.8% accuracy but be entirely useless.

Instead, we optimized for **PR-AUC (Precision-Recall Area Under Curve)**. We trained five distinct models:
1. Logistic Regression (Baseline)
2. Decision Tree
3. Support Vector Machine (Linear)
4. Random Forest
5. XGBoost (Gradient Boosting)

---

## 4. Model Evaluation & Results

**XGBoost emerged as the clear winner**, significantly outperforming the baseline models.

| Metric | Random Forest | XGBoost (Best) | Interpretation |
| :--- | :--- | :--- | :--- |
| **Recall** | ~0.78 | **~0.82** | Catches 82% of all actual fraud. |
| **Precision** | ~0.93 | **~0.95** | When it flags fraud, it is correct 95% of the time. |
| **F1-Score** | ~0.85 | **~0.88** | Harmonic mean of Precision and Recall. |
| **PR-AUC** | ~0.85 | **~0.88** | Overall performance across all probability thresholds. |

The XGBoost model, combined with `scale_pos_weight` to naturally handle the class imbalance, proved highly capable of separating the complex, non-linear decision boundaries required for this dataset.

### Explainability (SHAP)
Utilizing SHAP (SHapley Additive exPlanations), we opened the "black box" of the XGBoost model. The analysis confirmed that `V14`, `V10`, and our engineered `V_Magnitude` feature were the primary drivers of fraud classification.

---

## 5. Business Recommendations

Based on the modeling results, we recommend the following implementations for the business:

### 1. Implement Cascading Probability Thresholds
Rather than a binary "Approve/Reject" system, utilize the model's output probabilities to drive tiered actions:
- **Low Risk (Prob < 0.20)**: Auto-approve instantly. (Frictionless customer experience).
- **Medium Risk (Prob 0.20 - 0.70)**: Step-up authentication. Trigger an SMS OTP, email verification, or in-app push notification.
- **High Risk (Prob > 0.70)**: Hard block the transaction and route to the human fraud investigation team.

### 2. Focus on "Test" Transactions
Implement strict velocity checks for accounts showing multiple "Micro" transactions (< $5) in a short window, particularly late at night, as our EDA proves this is a strong precursor to large-scale fraud.

### 3. Continuous Retraining (MLOps)
Fraud is adversarial; as models improve, fraudsters change tactics (Concept Drift). The XGBoost model must be retrained on a rolling 30-day window of new transaction data to maintain its 88% PR-AUC performance.

---

## 6. Future Work
- **Graph/Network Features**: Incorporate relationship data (e.g., "Has this merchant terminal seen fraud from other cards recently?").
- **Sequential Modeling**: Utilize Recurrent Neural Networks (RNNs) to look at a user's sequence of transactions rather than analyzing each transaction in isolation.
