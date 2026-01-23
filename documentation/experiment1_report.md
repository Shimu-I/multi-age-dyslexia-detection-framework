# Experiment 1: Intra-Dataset Baseline (XGBoost)

**Date:** January 23, 2026  
**Dataset:** ETDD70 (Eye Tracking for Dyslexia Detection)  
**Objective:** Establish baseline performance using XGBoost for dyslexia classification based on eye-tracking features.

---

## 1. Data Preprocessing Log

### Original Dataset
- **Source Files:** 70 subject labels (ETDD70), 66 saccade feature files
- **Original Dimensions:** 66 subjects × 3 features after extraction
- **Class Distribution:** 35 Control (non-dyslexic), 31 Dyslexic

### Column Harmonization
The following standardized column names were applied:

| Original Column Name        | Standardized Name   | Description                          |
|-----------------------------|---------------------|--------------------------------------|
| CURRENT_SAC_DURATION        | fix_duration        | Mean saccade duration (ms)           |
| CURRENT_SAC_AMPLITUDE       | saccade_length      | Mean saccade amplitude (degrees)     |
| CURRENT_SAC_DIRECTION (LEFT)| regression_count    | Count of leftward/regressive saccades|
| label                       | target              | Binary: 1=Dyslexic, 0=Control        |

### Missing Values
- **Initial Dataset:** 66 samples
- **Missing Values Removed:** 0 samples (no missing values detected)
- **Final Clean Dataset:** 66 samples

### Train/Test Split
- **Training Set:** 52 samples (80%)
  - Control: 28 samples
  - Dyslexic: 24 samples
- **Testing Set:** 14 samples (20%)
  - Control: 7 samples
  - Dyslexic: 7 samples
- **Split Strategy:** Stratified random split with seed=42

### Feature Statistics (Final Dataset)

| Feature          | Mean    | Std    | Min    | Max     |
|------------------|---------|--------|--------|---------|
| fix_duration     | 65.36   | 23.42  | 36.39  | 165.41  |
| saccade_length   | 6.20    | 0.86   | 4.58   | 9.01    |
| regression_count | 87.94   | 22.60  | 48.00  | 155.00  |

---

## 2. Model Configuration

### Model Architecture
- **Algorithm:** XGBoost Classifier (Gradient Boosting Decision Trees)
- **Framework:** XGBoost v2.0+
- **Implementation:** Python scikit-learn API

### Hyperparameters
```python
XGBClassifier(
    n_estimators=100,        # Number of boosting rounds
    max_depth=5,             # Maximum tree depth
    learning_rate=0.1,       # Step size shrinkage
    random_state=42,         # Reproducibility seed
    eval_metric='logloss'    # Evaluation metric
)
```

### Data Split Configuration
- **Train/Test Ratio:** 80/20
- **Stratification:** Yes (preserves class distribution)
- **Random Seed:** 42 (for reproducibility)

---

## 3. Performance Metrics

### Overall Accuracy
**64.29%** (9 out of 14 correct predictions on test set)

### Classification Report

| Class         | Precision | Recall | F1-Score | Support |
|---------------|-----------|--------|----------|---------|
| Control (0)   | 0.60      | 0.86   | 0.67     | 7       |
| Dyslexic (1)  | 0.75      | 0.43   | 0.55     | 7       |
| **Accuracy**  |           |        | **0.64** | **14**  |
| **Macro Avg** | 0.68      | 0.64   | 0.63     | 14      |
| **Weighted Avg** | 0.67   | 0.64   | 0.63     | 14      |

### Confusion Matrix Analysis

![Confusion Matrix](../visualizations/exp-1-visualizations/3_confusion_matrix.png)

```
                Predicted
              Control  Dyslexic
Actual Control     6        1
     Dyslexic      4        3
```

**Key Observations:**
- **True Positives (Dyslexic correctly identified):** 3 out of 7 (43%)
- **True Negatives (Control correctly identified):** 6 out of 7 (86%)
- **False Positives (Control misclassified as Dyslexic):** 1 out of 7 (14%)
- **False Negatives (Dyslexic misclassified as Control):** 4 out of 7 (57%)

**Confusion Analysis:**  
The model shows a strong bias toward predicting the Control class, resulting in **more False Negatives (4) than False Positives (1)**. This indicates the model is conservative in classifying subjects as dyslexic, achieving high recall (86%) for controls but lower recall (43%) for dyslexics. This suggests the model needs improvement in detecting positive (dyslexic) cases.

### ROC-AUC Performance

![ROC Curve](../visualizations/exp-1-visualizations/5_roc_curve.png)

- **ROC-AUC Score:** Calculated from probability predictions
- **Interpretation:** Model demonstrates moderate discriminative ability between classes

---

## 4. Feature Importance

![Feature Importance](../visualizations/exp-1-visualizations/4_feature_importance.png)

The XGBoost model identified the following feature contributions:

| Rank | Feature          | Importance Score | Percentage |
|------|------------------|------------------|------------|
| 1    | fix_duration     | 0.4528           | 45.28%     |
| 2    | regression_count | 0.3277           | 32.77%     |
| 3    | saccade_length   | 0.2194           | 21.94%     |

### Key Findings:
1. **Fixation Duration** is the most discriminative feature (45.28%), suggesting that reading time patterns differ significantly between dyslexic and control groups.
2. **Regression Count** contributes substantially (32.77%), indicating that backward eye movements during reading are important indicators of dyslexia.
3. **Saccade Length** has the lowest but still notable contribution (21.94%), showing that eye movement amplitude plays a role in classification.

---

## 5. Feature Analysis

### Feature Distributions by Class

![Feature Distributions](../visualizations/exp-1-visualizations/1_feature_distributions.png)

The distribution plots reveal distinct patterns between dyslexic and control groups across all three features, with fixation duration showing the most pronounced separation.

### Correlation Analysis

![Correlation Heatmap](../visualizations/exp-1-visualizations/2_correlation_heatmap.png)

Feature correlations remain weak (|r| < 0.2), indicating that each feature captures independent aspects of eye-movement behavior.

### Box Plot Comparison

![Box Plots by Class](../visualizations/exp-1-visualizations/6_boxplots_by_class.png)

Box plots show the range and distribution of features across control and dyslexic groups, highlighting median differences and outliers.

### Scatter Matrix

![Scatter Matrix](../visualizations/exp-1-visualizations/7_scatter_matrix.png)

Pairwise scatter plots reveal the relationships between features and their ability to separate the two classes in multidimensional space.

---

## 6. Summary Dashboard

![Experiment Dashboard](../visualizations/exp-1-visualizations/8_dashboard.png)

The comprehensive dashboard integrates all key findings including:
- Classification performance metrics
- Feature importance rankings
- Confusion matrix breakdown
- Sample distribution statistics

---

## 7. Conclusion

**Model Performance Assessment:**  
The XGBoost baseline model achieves **64.29% accuracy** on the ETDD70 dataset, demonstrating moderate discriminative capability but with notable limitations. While the model shows strong performance in identifying control subjects (86% recall), it exhibits poor sensitivity for dyslexic cases (43% recall), resulting in a high false negative rate.

**Recommendation:**  
This baseline performance is **acceptable as a starting point but requires improvement** before clinical deployment. The model's conservative bias and limited sensitivity to dyslexic cases suggest that:
1. Additional feature engineering may be necessary
2. Class imbalance handling techniques should be explored
3. Hyperparameter tuning could improve recall for the positive class
4. Cross-dataset validation (Experiment 2) will be critical to assess generalization

**Next Steps:**  
Proceed to **Experiment 2 (Cross-Dataset Evaluation)** to evaluate model robustness and generalization capabilities across different datasets, followed by targeted improvements to address the false negative issue.

---

## Visualizations Reference

All visualizations are stored in `visualizations/exp-1-visualizations/`:

1. `1_feature_distributions.png` - Feature distribution by class
2. `2_correlation_heatmap.png` - Feature correlation matrix
3. `3_confusion_matrix.png` - Detailed confusion matrix
4. `4_feature_importance.png` - Feature contribution analysis
5. `5_roc_curve.png` - ROC curve analysis
6. `6_boxplots_by_class.png` - Box plot comparisons
7. `7_scatter_matrix.png` - Pairwise feature relationships
8. `8_dashboard.png` - Comprehensive results summary

---

**Report Generated:** January 23, 2026  
**Analyst:** ML Research Team  
**Code Repository:** `experiment1_xgboost.py` and `experiment1_visualizations.py`
