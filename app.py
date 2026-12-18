"""K-Fold Stability Explorer — Streamlit Web Application (Case Study No. 92)."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# Page Configuration & Subtle Professional Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="K-Fold Stability Explorer | Tea Leaf Grade Classifier",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .header-box {
            background-color: #f4f7f5;
            border-left: 5px solid #2e7d32;
            padding: 1.2rem 1.5rem;
            border-radius: 6px;
            margin-bottom: 1.2rem;
        }
        .header-title {
            font-size: 1.9rem;
            font-weight: 700;
            color: #1b4332;
            margin: 0 0 0.3rem 0;
        }
        .header-subtitle {
            font-size: 0.98rem;
            color: #37474f;
            margin: 0;
            line-height: 1.5;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #e0e6e3;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        }
        .section-divider {
            margin: 1.6rem 0 1.2rem 0;
            border-top: 1px solid #e5e9e7;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data & Evaluation Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset(csv_path: str = "tea_leaf_dataset.csv") -> pd.DataFrame:
    """Load the synthetic tea leaf dataset."""
    return pd.read_csv(csv_path)


def evaluate_kfold(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    random_state: int = 42,
    max_depth: int | None = None,
) -> dict:
    """Run StratifiedKFold cross-validation using DecisionTreeClassifier."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    scores = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
    return {
        "k": n_splits,
        "scores": scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "spread": float(np.max(scores) - np.min(scores)),
    }


def evaluate_single_split(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
    max_depth: int | None = None,
) -> float:
    """Evaluate a single stratified 80:20 train-test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    clf.fit(X_train, y_train)
    return float(accuracy_score(y_test, clf.predict(X_test)))


def interpret_stability(mean_acc: float, std_acc: float, spread_acc: float, single_acc: float) -> list[str]:
    """Generate dynamic, data-driven stability interpretations."""
    mean_pct = mean_acc * 100
    std_pct = std_acc * 100
    spread_pct = spread_acc * 100
    single_pct = single_acc * 100
    diff_pct = single_pct - mean_pct

    insights = []

    if std_pct < 2.5:
        insights.append(
            f"**High Fold Consistency (Std = {std_pct:.2f}%):** The model performs uniformly across all folds, "
            "indicating low sensitivity to how the data is partitioned."
        )
    elif std_pct < 5.0:
        insights.append(
            f"**Moderate Fold Variance (Std = {std_pct:.2f}%):** Performance shifts moderately between folds, "
            "showing some dependence on which samples fall into the validation subset."
        )
    else:
        insights.append(
            f"**High Fold Variance (Std = {std_pct:.2f}%):** Accuracy fluctuates noticeably across folds, "
            "meaning the Decision Tree is sensitive to specific training/validation sample partitions."
        )

    if spread_pct >= 12.0:
        insights.append(
            f"**Large Accuracy Spread ({spread_pct:.2f}%):** The gap between the best and worst fold is wide. "
            "Relying on a single test split could easily give an overly optimistic or pessimistic view."
        )
    else:
        insights.append(
            f"**Controlled Accuracy Spread ({spread_pct:.2f}%):** The difference between the highest and lowest "
            "fold scores remains bounded within a narrow band."
        )

    direction = "higher" if diff_pct > 0 else "lower" if diff_pct < 0 else "equal"
    if abs(diff_pct) < 0.5:
        insights.append(
            f"**Single Split Alignment:** The single 80:20 split ({single_pct:.2f}%) closely matches the "
            f"cross-validation mean ({mean_pct:.2f}%), though K-Fold still provides stronger statistical confidence."
        )
    else:
        insights.append(
            f"**Single Split vs. CV Mean:** The single 80:20 split ({single_pct:.2f}%) is **{abs(diff_pct):.2f}% "
            f"{direction}** than the K-Fold mean ({mean_pct:.2f}%), demonstrating how a single split can slightly "
            "overestimate or underestimate true generalization accuracy."
        )

    return insights


# ---------------------------------------------------------------------------
# Load Data
# ---------------------------------------------------------------------------
DATASET_PATH = os.path.join(os.path.dirname(__file__), "tea_leaf_dataset.csv")
df = load_dataset(DATASET_PATH)
FEATURE_COLS = ["leaf_size", "moisture", "colour_index", "tenderness_score"]
X = df[FEATURE_COLS]
y = df["grade"]

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Experiment Controls")
    n_folds = st.slider(
        "Number of Folds (K)",
        min_value=3,
        max_value=10,
        value=5,
        step=1,
        help="Select between 3 and 10 folds for Stratified K-Fold Cross-Validation.",
    )

    use_pruning = st.checkbox(
        "Limit Tree Max Depth",
        value=False,
        help="Optional: constrain Decision Tree depth to observe bias-variance impact.",
    )
    max_depth = st.slider("Max Depth", 2, 12, 5) if use_pruning else None

    random_state = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=999,
        value=42,
        step=1,
        help="Fixed seed ensures reproducible fold splits and tree training.",
    )

    st.markdown("---")
    st.markdown(
        "**Case Study No. 92**  \n"
        "Machine Learning Fundamentals  \n"
        "Module VI – Model Evaluation & Validation"
    )

# ---------------------------------------------------------------------------
# A. Header Section
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-box">
        <div class="header-title">K-Fold Stability Explorer</div>
        <p class="header-subtitle">
            <strong>Tea Leaf Grade Classifier (Case Study No. 92)</strong> — Evaluate whether a
            <code>DecisionTreeClassifier</code> delivers stable accuracy across data partitions or depends on a
            lucky train-test split using <code>StratifiedKFold</code> cross-validation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# B. Dataset Overview
# ---------------------------------------------------------------------------
st.subheader("1. Dataset Overview")
ov_c1, ov_c2, ov_c3 = st.columns(3)
ov_c1.metric("Total Samples", f"{len(df)}")
ov_c2.metric("Input Features", f"{len(FEATURE_COLS)}")
ov_c3.metric("Grade Categories", f"{df['grade'].nunique()} (A, B, C)")

tab_preview, tab_dist = st.tabs(["Dataset Preview", "Class Distribution"])
with tab_preview:
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)
with tab_dist:
    grade_counts = df["grade"].value_counts().sort_index()
    fig_dist, ax_dist = plt.subplots(figsize=(6.5, 3.0))
    bars = ax_dist.bar(
        grade_counts.index,
        grade_counts.values,
        color=["#2e7d32", "#558b2f", "#8bc34a"],
        edgecolor="#1b5e20",
        width=0.5,
    )
    ax_dist.set_title("Sample Count per Tea Leaf Grade", fontsize=11, fontweight="bold")
    ax_dist.set_xlabel("Grade")
    ax_dist.set_ylabel("Count")
    ax_dist.set_ylim(0, max(grade_counts.values) * 1.2)
    ax_dist.spines["top"].set_visible(False)
    ax_dist.spines["right"].set_visible(False)
    for bar in bars:
        h = bar.get_height()
        ax_dist.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{int(h)}", ha="center", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig_dist)
    plt.close(fig_dist)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# C & D. Fold Selection & Performance Metrics
# ---------------------------------------------------------------------------
res_k = evaluate_kfold(X, y, n_splits=n_folds, random_state=int(random_state), max_depth=max_depth)
single_acc = evaluate_single_split(X, y, random_state=int(random_state), max_depth=max_depth)

st.subheader(f"2. Performance Metrics ({n_folds}-Fold Stratified CV)")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Mean Accuracy", f"{res_k['mean'] * 100:.2f}%")
m2.metric("Std Deviation", f"{res_k['std'] * 100:.2f}%")
m3.metric("Min Accuracy", f"{res_k['min'] * 100:.2f}%")
m4.metric("Max Accuracy", f"{res_k['max'] * 100:.2f}%")
m5.metric("Accuracy Spread", f"{res_k['spread'] * 100:.2f}%")

# ---------------------------------------------------------------------------
# E. Fold-Wise Accuracy Chart & F. Results Table
# ---------------------------------------------------------------------------
st.subheader(f"3. Fold-Wise Accuracy Analysis (K = {n_folds})")
col_chart, col_table = st.columns([1.35, 1.0])

with col_chart:
    fold_labels = [f"Fold {i}" for i in range(1, n_folds + 1)]
    scores_pct = res_k["scores"] * 100
    mean_pct = res_k["mean"] * 100
    std_pct = res_k["std"] * 100

    fig_fold, ax_fold = plt.subplots(figsize=(7.5, 4.2))
    bar_colors = ["#2e7d32" if s >= mean_pct else "#7cb342" for s in scores_pct]
    bars = ax_fold.bar(fold_labels, scores_pct, color=bar_colors, edgecolor="#1b5e20", alpha=0.9, label="Fold Accuracy")
    ax_fold.axhline(mean_pct, color="#d84315", linestyle="--", linewidth=2.0, label=f"Mean Accuracy ({mean_pct:.2f}%)")
    ax_fold.axhspan(
        max(0, mean_pct - std_pct),
        min(100, mean_pct + std_pct),
        color="#ffab91",
        alpha=0.22,
        label=f"±1 Std Dev (±{std_pct:.2f}%)",
    )
    ax_fold.set_title(f"Decision Tree Accuracy Across {n_folds} Stratified Folds", fontsize=12, fontweight="bold")
    ax_fold.set_xlabel("Validation Fold")
    ax_fold.set_ylabel("Accuracy (%)")
    ax_fold.set_ylim(0, 100)
    ax_fold.spines["top"].set_visible(False)
    ax_fold.spines["right"].set_visible(False)
    ax_fold.legend(loc="lower right", fontsize=9)

    for bar in bars:
        h = bar.get_height()
        ax_fold.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig_fold)
    plt.close(fig_fold)

with col_table:
    fold_rows = []
    for idx, sc in enumerate(res_k["scores"], start=1):
        sc_pct = sc * 100
        diff = sc_pct - mean_pct
        if abs(diff) <= 1.0:
            interp = "Consistent (Near Mean)"
        elif diff > 1.0:
            interp = f"Above Mean (+{diff:.2f}%)"
        else:
            interp = f"Below Mean ({diff:.2f}%)"
        fold_rows.append(
            {
                "Fold": f"Fold {idx}",
                "Fold Accuracy": f"{sc_pct:.2f}%",
                "Mean Accuracy": f"{mean_pct:.2f}%",
                "Interpretation": interp,
            }
        )
    st.dataframe(pd.DataFrame(fold_rows), use_container_width=True, hide_index=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# G. Model Comparison: Single Split vs 3-Fold, 5-Fold, 10-Fold
# ---------------------------------------------------------------------------
st.subheader("4. Single Train-Test Split vs. K-Fold Cross-Validation")

res_3 = evaluate_kfold(X, y, n_splits=3, random_state=int(random_state), max_depth=max_depth)
res_5 = evaluate_kfold(X, y, n_splits=5, random_state=int(random_state), max_depth=max_depth)
res_10 = evaluate_kfold(X, y, n_splits=10, random_state=int(random_state), max_depth=max_depth)

comp_df = pd.DataFrame(
    [
        {
            "Evaluation Method": "Single Split (80:20)",
            "Mean Accuracy (%)": round(single_acc * 100, 2),
            "Std Deviation (%)": 0.00,
            "Min (%)": round(single_acc * 100, 2),
            "Max (%)": round(single_acc * 100, 2),
            "Spread (%)": 0.00,
        },
        {
            "Evaluation Method": "3-Fold Stratified CV",
            "Mean Accuracy (%)": round(res_3["mean"] * 100, 2),
            "Std Deviation (%)": round(res_3["std"] * 100, 2),
            "Min (%)": round(res_3["min"] * 100, 2),
            "Max (%)": round(res_3["max"] * 100, 2),
            "Spread (%)": round(res_3["spread"] * 100, 2),
        },
        {
            "Evaluation Method": "5-Fold Stratified CV",
            "Mean Accuracy (%)": round(res_5["mean"] * 100, 2),
            "Std Deviation (%)": round(res_5["std"] * 100, 2),
            "Min (%)": round(res_5["min"] * 100, 2),
            "Max (%)": round(res_5["max"] * 100, 2),
            "Spread (%)": round(res_5["spread"] * 100, 2),
        },
        {
            "Evaluation Method": "10-Fold Stratified CV",
            "Mean Accuracy (%)": round(res_10["mean"] * 100, 2),
            "Std Deviation (%)": round(res_10["std"] * 100, 2),
            "Min (%)": round(res_10["min"] * 100, 2),
            "Max (%)": round(res_10["max"] * 100, 2),
            "Spread (%)": round(res_10["spread"] * 100, 2),
        },
    ]
)

cmp_c1, cmp_c2 = st.columns([1.1, 1.0])
with cmp_c1:
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

with cmp_c2:
    fig_cmp, ax_cmp = plt.subplots(figsize=(6.8, 3.6))
    methods = comp_df["Evaluation Method"].tolist()
    means = comp_df["Mean Accuracy (%)"].tolist()
    stds = comp_df["Std Deviation (%)"].tolist()
    colors_cmp = ["#546e7a", "#66bb6a", "#2e7d32", "#1b5e20"]

    bars_c = ax_cmp.bar(methods, means, yerr=stds, capsize=5, color=colors_cmp, edgecolor="#263238", alpha=0.9)
    ax_cmp.set_title("Comparison: Single Split vs. K-Fold Means (±1 Std)", fontsize=11, fontweight="bold")
    ax_cmp.set_ylabel("Accuracy (%)")
    ax_cmp.set_ylim(0, 100)
    ax_cmp.tick_params(axis="x", rotation=12)
    ax_cmp.spines["top"].set_visible(False)
    ax_cmp.spines["right"].set_visible(False)
    for bar, m in zip(bars_c, means):
        ax_cmp.text(bar.get_x() + bar.get_width() / 2, m + 4.0, f"{m:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig_cmp)
    plt.close(fig_cmp)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# H. Dynamic Model Stability Interpretation
# ---------------------------------------------------------------------------
st.subheader("5. Model Stability Interpretation")
for point in interpret_stability(res_k["mean"], res_k["std"], res_k["spread"], single_acc):
    st.markdown(f"- {point}")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# I. Technical Information
# ---------------------------------------------------------------------------
st.subheader("6. Technical Reference")
with st.expander("Click to view key concepts (K-Fold CV, Decision Tree, Accuracy, Std Dev & Stability)", expanded=False):
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            """
            - **What is K-Fold Cross-Validation?**  
              The dataset is split into $K$ equal-sized folds. The model trains on $K-1$ folds and tests on the remaining fold, repeating $K$ times so every sample is tested once.
            - **Why is StratifiedKFold used?**  
              `StratifiedKFold` preserves the exact class ratio (`A`, `B`, `C`) inside every fold, preventing biased scores caused by class imbalance in small folds.
            - **What is a Decision Tree?**  
              A non-parametric supervised learning model that splits features recursively using impurity criteria (Gini/Entropy) to classify tea leaf grades.
            """
        )
    with t2:
        st.markdown(
            """
            - **What does Accuracy mean?**  
              The proportion of tea leaf samples classified into the correct grade out of all validation samples in that fold.
            - **What is Standard Deviation?**  
              A measure of how much fold accuracies vary around the mean. Lower standard deviation means more consistent performance.
            - **Why is Model Stability important?**  
              A tea estate needs reliable predictions on unseen harvests. High stability ensures accuracy is genuine rather than an artifact of a lucky train-test split.
            """
        )
