# Model Stability Report: K-Fold Stability Explorer for a Tea Leaf Grade Classifier

**Case Study No. 92** | **Subject:** Machine Learning Fundamentals (Module VI – Model Evaluation & Validation)

---

## 1. Introduction to the Problem
In agricultural quality grading, a tea estate relies on a machine learning classifier to categorize harvested tea leaves into quality grades (`A`, `B`, `C`). A critical validation question is whether the classifier's reported accuracy represents true generalization capability or merely a "lucky" train-test split. Relying on a single data partition can mislead stakeholders if test samples happen to be unusually easy or unusually hard.

## 2. Dataset Generation and Features
A reproducible synthetic dataset (`tea_leaf_dataset.csv`) of **500 unique tea leaf samples** was generated using a fixed random seed (`seed = 42`) with zero missing or duplicate records. Each sample has four numerical features:
- `leaf_size` (12.0–45.0 cm²)
- `moisture` (62.0–84.0 %)
- `colour_index` (40.0–98.0 chlorophyll/greenness index)
- `tenderness_score` (2.0–9.8 pliability score)

Grades were assigned using a domain-driven quality score with controlled Gaussian noise, yielding balanced classes: **A (165)**, **B (170)**, and **C (165)**.

## 3. Machine Learning Algorithm & Methodology
We used Scikit-Learn's **`DecisionTreeClassifier(random_state=42)`** paired with **`StratifiedKFold(shuffle=True, random_state=42)`** and `cross_val_score`. `StratifiedKFold` was chosen over plain `KFold` because it preserves the exact class proportions (`A`, `B`, `C`) in every fold, preventing biased accuracy estimates. Experiments were conducted for **3, 5, and 10 folds**, and compared against a **single stratified 80:20 `train_test_split`**.

## 4. Experimental Results
| Evaluation Method | Individual Fold Scores | Mean Accuracy | Std Dev | Spread (Max − Min) |
| :--- | :--- | :---: | :---: | :---: |
| **Single 80:20 Split** | 71.00% | 71.00% | — | — |
| **3-Fold Stratified CV** | 68.86%, 71.26%, 68.67% | 69.60% | 1.18% | 2.58% |
| **5-Fold Stratified CV** | 73.00%, 65.00%, 68.00%, 67.00%, 73.00% | 69.20% | 3.25% | 8.00% |
| **10-Fold Stratified CV** | 76.00%, 78.00%, 56.00%, 70.00%, 78.00%, 66.00%, 68.00%, 66.00%, 78.00%, 74.00% | 71.00% | 6.83% | 22.00% |

## 5. Comparison with Single Train-Test Split & Interpretation of Spread
The single 80:20 split achieved **71.00%**, which appears slightly optimistic compared to the 5-fold mean (**69.20%**) and 3-fold mean (**69.60%**). More importantly, examining fold-wise spread reveals how sensitive an unpruned Decision Tree is to data partitioning:
- At **3-Fold**, larger validation subsets (~167 samples) smooth out variance, yielding a tight **1.18%** standard deviation and **2.58%** spread.
- At **5-Fold**, standard deviation is **3.25%** with an **8.00%** spread (65.00% to 73.00%).
- At **10-Fold**, smaller validation subsets (50 samples each) expose high variance: standard deviation jumps to **6.83%** and spread reaches **22.00%** (56.00% to 78.00%).

A **large spread** means the model's accuracy fluctuates substantially depending on which samples appear in the validation fold—proving that a single 10% or 20% test split could easily overstate or understate real-world performance.

## 6. Conclusion
Across all $K$ configurations, the Decision Tree's true expected accuracy is consistently centered around **69.2%–71.0%**. **5-Fold Stratified Cross-Validation** provides the best bias-variance trade-off for this 500-sample dataset, whereas a single train-test split fails to capture fold-to-fold variance. For production deployment, K-Fold validation should be mandatory, and tree pruning or ensemble methods (such as Random Forest) are recommended to reduce the observed variance.
