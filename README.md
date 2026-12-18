# K-Fold Stability Explorer for a Tea Leaf Grade Classifier

**Case Study No. 92** | **Subject:** Machine Learning Fundamentals | **Module VI – Model Evaluation & Validation**

---

## Project Overview
A tea estate wants to verify whether its tea leaf grade classification model (`A`, `B`, `C`) delivers **consistent, stable accuracy** across different data partitions or relies on a **lucky train-test split**. This project implements an end-to-end Machine Learning analysis and an interactive **Streamlit** dashboard (`K-Fold Stability Explorer`) using a `DecisionTreeClassifier` and `StratifiedKFold` cross-validation.

## Technologies Used
- **Python** — Core programming language
- **Pandas & NumPy** — Data processing and numerical computation
- **Scikit-learn** — `DecisionTreeClassifier`, `StratifiedKFold`, `cross_val_score`, `train_test_split`
- **Matplotlib** — Fold-wise accuracy bar charts and comparison plots
- **Streamlit** — Interactive web dashboard
- **Jupyter Notebook** — Reproducible ML experiments and EDA

## Project Structure
```text
tea_leaf_kfold_project/
│
├── app.py                             # Interactive Streamlit dashboard
├── Tea_Leaf_KFold_Analysis.ipynb      # Complete 18-section Jupyter Notebook
├── tea_leaf_dataset.csv               # Synthetic dataset (500 tea leaf samples)
├── generate_dataset.py                # Reproducible dataset generator script
├── Tea_Leaf_KFold_Presentation.pptx   # Examiner presentation slides
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation
│
├── results/
│   └── fold_results.csv               # Exported 3, 5, 10-fold experimental results
│
└── report/
    └── Model_Stability_Report.md      # Half-page academic stability report
```

## Dataset Description
`tea_leaf_dataset.csv` contains **500 unique synthetic samples** with zero missing or duplicate rows:
- `leaf_size`: Leaf surface area in cm² (12.0–45.0)
- `moisture`: Moisture percentage (62.0–84.0%)
- `colour_index`: Chlorophyll/greenness index (40.0–98.0)
- `tenderness_score`: Leaf softness/pliability score (2.0–9.8)
- `grade`: Target class — `A` (165), `B` (170), `C` (165)

## Methodology & Key Results
All experiments use `DecisionTreeClassifier(random_state=42)` and `StratifiedKFold(shuffle=True, random_state=42)`:
- **Single 80:20 Split:** `71.00%`
- **3-Fold Stratified CV:** Mean `69.60%` | Std `1.18%` | Spread `2.58%`
- **5-Fold Stratified CV:** Mean `69.20%` | Std `3.25%` | Spread `8.00%`
- **10-Fold Stratified CV:** Mean `71.00%` | Std `6.83%` | Spread `22.00%`

## Installation & Execution Instructions
1. **Navigate to the project directory:**
   ```bash
   cd tea_leaf_kfold_project
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
4. **Open the Jupyter Notebook (optional):**
   ```bash
   jupyter notebook Tea_Leaf_KFold_Analysis.ipynb
   ```

## Expected Application Features
- Interactive **K-Fold slider (3 to 10)** that dynamically recomputes fold scores, mean, standard deviation, min, max, and spread.
- **Metric cards (`st.metric`)** and **Matplotlib bar charts (`st.pyplot`)** with a horizontal mean line and ±1 std band.
- **Single Split vs. K-Fold comparison table & chart**.
- **Automated stability interpretation** and **technical reference** section.
