"""Reproducible synthetic tea leaf dataset generator for Case Study No. 92."""

import numpy as np
import pandas as pd


def generate_tea_leaf_dataset(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate 500 unique synthetic tea leaf samples with realistic feature-grade logic."""
    rng = np.random.default_rng(seed)

    # Realistic agricultural feature ranges
    leaf_size = rng.uniform(12.0, 45.0, size=n_samples)        # cm^2 (smaller = younger/higher grade)
    moisture = rng.uniform(62.0, 84.0, size=n_samples)         # % (optimal ~76-80%)
    colour_index = rng.uniform(40.0, 98.0, size=n_samples)     # 0-100 chlorophyll/greenness index
    tenderness_score = rng.uniform(2.0, 9.8, size=n_samples)   # 1-10 pliability/softness score

    # Domain-driven latent quality score + controlled noise
    moisture_optimality = 1.0 - np.abs(moisture - 77.0) / 15.0
    quality_score = (
        0.38 * (tenderness_score / 10.0)
        + 0.32 * (colour_index / 100.0)
        + 0.20 * (1.0 - (leaf_size - 12.0) / 33.0)
        + 0.10 * moisture_optimality
        + rng.normal(0.0, 0.035, size=n_samples)
    )

    q_low, q_high = np.quantile(quality_score, [0.33, 0.67])
    grades = np.where(
        quality_score >= q_high,
        "A",
        np.where(quality_score >= q_low, "B", "C"),
    )

    df = pd.DataFrame(
        {
            "leaf_size": np.round(leaf_size, 2),
            "moisture": np.round(moisture, 2),
            "colour_index": np.round(colour_index, 2),
            "tenderness_score": np.round(tenderness_score, 2),
            "grade": grades,
        }
    )
    # Ensure no duplicates or missing values
    df = df.drop_duplicates().reset_index(drop=True)
    return df


if __name__ == "__main__":
    dataset = generate_tea_leaf_dataset(n_samples=500, seed=42)
    dataset.to_csv("tea_leaf_dataset.csv", index=False)
    print(f"Generated {len(dataset)} samples -> tea_leaf_dataset.csv")
    print(dataset["grade"].value_counts().sort_index())
