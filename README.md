# student_dropout_ml
Predicting Student Dropout &amp; Academic Performance Using ML — UK Case Study

# Predicting Student Dropout & Academic Performance Using ML — UK Case Study

## 📌 Project Overview
This dissertation applies machine learning to predict student dropout and academic success in UK higher education, using the [UCI Machine Learning Repository dataset](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (4,424 students, 36 features). The CRISP-DM framework guided the end-to-end pipeline — from data preparation through model evaluation.

**Models built:** Logistic Regression · Random Forest · Stacked Ensemble (SVM + KNN + Gradient Boosting)

---

## 📊 Key Visualisations

### 1. Class Distribution Before & After SMOTE
The raw dataset was imbalanced — more graduates than dropouts. SMOTE was applied to the training set to balance both classes to 1,767 samples each, giving the model equal exposure to both outcomes.

<img width="744" height="530" alt="Image" src="https://github.com/user-attachments/assets/75815b1f-2e11-4772-813a-d70100e8b7fe" />
> *Fig. 10 in the report shows a before/after bar chart of class distribution.*

### 2. Model Performance — Classification Report Summary

| Metric | Logistic Regression | Random Forest | Stacked (SVM, KNN, GB) |
|---|---|---|---|
| Precision (Dropout) | 0.92 | 0.93 | 0.93 |
| Recall (Dropout) | 0.85 | 0.82 | 0.84 |
| F1-score (Dropout) | 0.88 | 0.87 | **0.89** |
| Recall (Success) | 0.95 | 0.96 | 0.96 |
| Accuracy | 0.91 | 0.91 | 0.91 |
| **AUC-ROC** | **0.9512** | 0.9511 | 0.9506 |

> *Fig. 14 — All three models matched on accuracy (0.91); Logistic Regression led on AUC-ROC; the Stacked model led on macro F1.*

### 3. Confusion Matrices (Figs. 10–12)
Separate confusion matrices were generated for each model on the 20% holdout test set (726 samples), revealing that all models correctly identified the majority of successful students (recall 0.95–0.96) while maintaining strong dropout precision (0.92–0.93).

---

## 🔑 Results & Conclusions
- All three models achieved **91% accuracy** — significantly outperforming dummy baselines (39–61%)
- **Logistic Regression** had the highest AUC-ROC (0.9512), making it the best discriminator between classes
- The **Stacked model** achieved the best balanced F1 (0.91 macro avg), suggesting it handles both classes most evenly
- SMOTE was critical — without it, models would have been biased toward predicting graduation
- Key dropout predictors include socioeconomic background, parental education, tuition payment status, and prior academic qualification

> **Future work:** test additional algorithms (e.g. neural networks), incorporate mental health and attendance features, and validate on live institutional data for real-world deployment.
