# Chapter 8: Model Evaluation and Metrics

Choosing the right evaluation metric is as important as building the right model. A model optimized for the wrong metric can be useless or even harmful in production.

---

## 8.1 Classification Metrics

### Confusion Matrix

|  | Predicted Positive | Predicted Negative |
|--|------------------|------------------|
| **Actual Positive** | TP (True Positive) | FN (False Negative) |
| **Actual Negative** | FP (False Positive) | TN (True Negative) |

**Numerical Example:** 100 samples, 40 actual positives:
- TP = 35, FN = 5 (missed 5 positives)
- FP = 10, TN = 50 (false alarms on 10 negatives)

```python
import numpy as np
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score)

y_true = np.array([1,1,1,1,1,0,0,0,0,0,1,1,0,0,1])
y_pred = np.array([1,1,1,0,0,1,0,0,0,0,1,1,0,1,1])

cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)
```

### Accuracy

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

**Misleading for imbalanced classes!** If 99% are negative, predicting "always negative" gives 99% accuracy.

### Precision

$$\text{Precision} = \frac{TP}{TP + FP}$$

"Of all predicted positives, what fraction are truly positive?"

Use when false positives are expensive (e.g., spam filter: don't block legitimate emails).

### Recall (Sensitivity / True Positive Rate)

$$\text{Recall} = \frac{TP}{TP + FN}$$

"Of all actual positives, what fraction did we catch?"

Use when false negatives are expensive (e.g., cancer detection: don't miss cancer cases).

### F1 Score

Harmonic mean of precision and recall:

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Balances both concerns. Better than accuracy for imbalanced data.

### F-beta Score

$$F_\beta = (1 + \beta^2) \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}$$

- $\beta = 0.5$: Precision matters more
- $\beta = 2$: Recall matters more

**Numerical Example:**

TP=35, FP=10, FN=5, TN=50:
- Precision = 35/45 = 0.778
- Recall = 35/40 = 0.875
- F1 = 2 × (0.778 × 0.875) / (0.778 + 0.875) = 0.824

```python
from sklearn.metrics import f1_score, fbeta_score

print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1:", f1_score(y_true, y_pred))
print("F2 (recall-focused):", fbeta_score(y_true, y_pred, beta=2))
print(classification_report(y_true, y_pred))
```

---

## 8.2 ROC Curve and AUC

The **ROC (Receiver Operating Characteristic)** curve plots TPR vs FPR at different thresholds.

$$\text{TPR} = \frac{TP}{TP+FN} = \text{Recall}, \quad \text{FPR} = \frac{FP}{FP+TN}$$

**AUC (Area Under Curve):** Probability that a randomly chosen positive example ranks higher than a randomly chosen negative.

- AUC = 1.0: perfect model
- AUC = 0.5: random model (no skill)
- AUC < 0.5: worse than random (predictions are inverted)

```python
from sklearn.metrics import roc_curve, auc

y_true_roc = np.array([0,0,0,0,0,1,1,1,1,1])
y_scores = np.array([0.1, 0.3, 0.4, 0.6, 0.7, 0.5, 0.6, 0.7, 0.8, 0.9])

fpr, tpr, thresholds = roc_curve(y_true_roc, y_scores)
roc_auc = auc(fpr, tpr)
print(f"AUC-ROC: {roc_auc:.4f}")

# Using sklearn directly
roc_auc = roc_auc_score(y_true_roc, y_scores)
print(f"AUC-ROC (sklearn): {roc_auc:.4f}")
```

---

## 8.3 Precision-Recall Curve and Average Precision

For highly imbalanced classes, PR curve is more informative than ROC.

- **Average Precision (AP):** Area under the PR curve.
- **Mean Average Precision (mAP):** Average AP across classes or IoU thresholds.

**In Computer Vision:** mAP is the standard metric for object detection (COCO, Pascal VOC).

```python
from sklearn.metrics import precision_recall_curve, average_precision_score

ap = average_precision_score(y_true_roc, y_scores)
print(f"Average Precision: {ap:.4f}")

precision_curve, recall_curve, _ = precision_recall_curve(y_true_roc, y_scores)
```

---

## 8.4 Multi-Class Metrics

```python
from sklearn.metrics import f1_score

y_true_mc = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
y_pred_mc = np.array([0, 2, 1, 0, 1, 2, 1, 1, 2])

print("Macro F1 (treats all classes equally):", 
      f1_score(y_true_mc, y_pred_mc, average='macro'))

print("Weighted F1 (weights by class frequency):", 
      f1_score(y_true_mc, y_pred_mc, average='weighted'))

print("Micro F1 (global TP, FP, FN):", 
      f1_score(y_true_mc, y_pred_mc, average='micro'))
```

**Use:**
- **Macro:** When all classes are equally important
- **Weighted:** When class frequencies matter (common in production)
- **Micro:** When each sample matters equally

---

## 8.5 Cross-Validation

Estimate generalization performance without a separate test set.

### K-Fold Cross-Validation

```python
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)

# Standard k-fold
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf, scoring='roc_auc')
print(f"5-Fold AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# Stratified k-fold (for classification)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf, scoring='f1')
print(f"Stratified 5-Fold F1: {scores.mean():.4f} ± {scores.std():.4f}")
```

### Leave-One-Out Cross-Validation (LOOCV)

Use $n-1$ for training, 1 for validation. Repeat $n$ times. Expensive but unbiased.

### Nested Cross-Validation

Use for hyperparameter tuning + model evaluation to avoid information leakage.

```python
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Inner CV: hyperparameter search
pipe = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(random_state=42))])
param_grid = {'clf__n_estimators': [50, 100], 'clf__max_depth': [5, 10, None]}

inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring='roc_auc')

# Outer CV: unbiased performance estimate
nested_scores = cross_val_score(grid_search, X, y, cv=outer_cv, scoring='roc_auc')
print(f"Nested CV AUC: {nested_scores.mean():.4f} ± {nested_scores.std():.4f}")
```

---

## 8.6 Regression Metrics Revisited

```python
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              r2_score, mean_absolute_percentage_error)

y_true_reg = np.array([100, 200, 300, 400, 500])
y_pred_reg = np.array([110, 195, 310, 385, 490])

print(f"MSE: {mean_squared_error(y_true_reg, y_pred_reg):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_true_reg, y_pred_reg)):.2f}")
print(f"MAE: {mean_absolute_error(y_true_reg, y_pred_reg):.2f}")
print(f"MAPE: {mean_absolute_percentage_error(y_true_reg, y_pred_reg)*100:.1f}%")
print(f"R²: {r2_score(y_true_reg, y_pred_reg):.4f}")

# Huber loss: robust to outliers like MAE but differentiable like MSE
def huber_loss(y_true, y_pred, delta=1.0):
    err = np.abs(y_true - y_pred)
    return np.where(err <= delta, 0.5 * err**2, delta * (err - 0.5 * delta)).mean()

print(f"Huber loss (delta=50): {huber_loss(y_true_reg, y_pred_reg, delta=50):.2f}")
```

---

## 8.7 Calibration

A **calibrated** model's predicted probabilities actually reflect true frequencies.

"If my model says 0.7 for 100 samples, about 70 should be positive."

```python
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

# Check calibration
fraction_of_positives, mean_predicted = calibration_curve(y_true_roc, y_scores, n_bins=5)

for actual, predicted in zip(fraction_of_positives, mean_predicted):
    print(f"Predicted: {predicted:.2f}, Actual: {actual:.2f}")

# Calibrate a model
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

svm = SVC(probability=False)
calibrated_svm = CalibratedClassifierCV(svm, cv=5, method='isotonic')
```

**In ML:** Calibration matters for: ranking (recommendation), decision-making (risk thresholds), and when probability outputs are used directly.

---

## 8.8 Metrics Summary by Task

| Task | Primary Metric | Secondary |
|------|---------------|-----------|
| Binary classification, balanced | AUC-ROC | F1, Accuracy |
| Binary classification, imbalanced | Average Precision | F1, AUC-ROC |
| Multi-class | Macro/Weighted F1 | Per-class metrics |
| Regression, symmetric errors | RMSE | R² |
| Regression, outliers present | MAE | MAPE |
| Object detection | mAP | IoU per class |
| Language models | Perplexity | BLEU, ROUGE |
| Ranking | NDCG, MAP | MRR |
| Clustering | Silhouette | NMI, ARI |

---

## Key Takeaways

- Never use accuracy alone for imbalanced classes. Use F1, AUC, or Average Precision.
- Precision and Recall have a tradeoff: choose based on which error type is more costly.
- AUC-ROC evaluates ranking quality across all thresholds. AP does the same but focuses on the positive class.
- Always use cross-validation for reliable performance estimates. Use nested CV when tuning hyperparameters.
- Model calibration matters when you need reliable probability estimates, not just classifications.
