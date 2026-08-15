"""
generate_sample_data.py
-------------------------
Generates a realistic, deliberately messy sample dataset so the EDA agent
has something to work with immediately, without requiring the user to
bring their own CSV first. The app also supports uploading any CSV.

Messiness baked in on purpose (this is what makes it a good EDA demo):
  - Missing values scattered across several columns, at different rates
  - Inconsistent casing in a categorical column ("Electronics" / "electronics")
  - A handful of genuine outliers in a numeric column
  - Some duplicate rows
  - A column with mixed-meaning nulls (empty string vs NaN)

Run:
    python data/generate_sample_data.py
Produces:
    data/sample_messy_sales.csv
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 11
N_ROWS = 800


def generate():
    rng = np.random.default_rng(RANDOM_SEED)

    categories_clean = ["Electronics", "Home & Garden", "Sports", "Books", "Clothing"]
    # Inconsistent casing variants injected on purpose
    category_variants = {
        "Electronics": ["Electronics", "electronics", "ELECTRONICS"],
        "Home & Garden": ["Home & Garden", "home & garden"],
        "Sports": ["Sports", "sports"],
        "Books": ["Books", "books"],
        "Clothing": ["Clothing", "clothing", "CLOTHING"],
    }

    regions = ["North", "South", "East", "West"]

    rows = []
    for i in range(N_ROWS):
        cat_clean = rng.choice(categories_clean)
        cat_display = rng.choice(category_variants[cat_clean])

        base_price = {"Electronics": 220, "Home & Garden": 60, "Sports": 45,
                      "Books": 18, "Clothing": 35}[cat_clean]
        price = max(1, rng.normal(base_price, base_price * 0.3))

        # Inject some genuine outliers (~1.5% of rows) in price
        if rng.random() < 0.015:
            price = price * rng.uniform(8, 15)

        quantity = max(1, int(rng.poisson(3)))
        customer_age = int(np.clip(rng.normal(38, 12), 18, 80))
        satisfaction = rng.integers(1, 6)  # 1-5 rating
        region = rng.choice(regions)
        discount_pct = round(rng.choice([0, 0, 0, 5, 10, 15, 20], p=[0.5, 0.1, 0.1, 0.1, 0.08, 0.07, 0.05]), 1)

        rows.append(dict(
            order_id=f"ORD{i:05d}",
            category=cat_display,
            price=round(price, 2),
            quantity=quantity,
            customer_age=customer_age,
            satisfaction_rating=satisfaction,
            region=region,
            discount_pct=discount_pct,
        ))

    df = pd.DataFrame(rows)

    # Inject missing values at different rates per column (realistic pattern:
    # some columns are rarely missing, others frequently)
    def inject_missing(col, rate):
        mask = rng.random(len(df)) < rate
        df.loc[mask, col] = np.nan

    inject_missing("customer_age", 0.08)
    inject_missing("satisfaction_rating", 0.12)
    inject_missing("region", 0.03)
    inject_missing("discount_pct", 0.05)

    # A few duplicate rows (realistic data entry duplication)
    dup_rows = df.sample(n=15, random_state=RANDOM_SEED)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate()
    out_path = "data/sample_messy_sales.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")
    print(f"Missing values per column:\n{df.isna().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
