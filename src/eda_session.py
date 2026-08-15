"""
eda_session.py
----------------
Holds the working dataframe and every analysis/cleaning operation the
agent can perform on it. This is the "hands" of the agent — each public
method here becomes a tool the agent can choose to call.

Design choice: operations are FIXED, well-tested functions (not free-form
code execution by the agent). This trades a little flexibility for much
higher reliability — the agent decides WHICH tool to call and WHEN, but
never writes arbitrary pandas code that could fail unpredictably mid-demo.

Every method returns a short, plain-text summary (what the agent reads and
reasons over) and, for chart-producing methods, also stores the actual
image in self.charts so the UI can render it separately from the agent's
text context (keeps the agent's context window small and charts don't need
to be re-described in text).
"""

import base64
import io
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


class EDASession:
    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.original_shape = None
        self.action_log: list = []
        self.charts: list = []  # [{title, image_base64}]

    # ---------- Data loading ----------

    def load_csv(self, path: str) -> str:
        self.df = pd.read_csv(path)
        self.original_shape = self.df.shape
        self.action_log.append(f"Loaded dataset from {path}: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self._profile_summary()

    def load_dataframe(self, df: pd.DataFrame, source_name: str = "uploaded file") -> str:
        self.df = df
        self.original_shape = df.shape
        self.action_log.append(f"Loaded dataset from {source_name}: {df.shape[0]} rows, {df.shape[1]} columns")
        return self._profile_summary()

    def _require_data(self):
        if self.df is None:
            raise ValueError("No dataset loaded yet.")

    def _profile_summary(self) -> str:
        df = self.df
        dtypes_summary = df.dtypes.astype(str).to_dict()
        lines = [
            f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
            f"Columns and types: {dtypes_summary}",
            f"Duplicate rows: {df.duplicated().sum()}",
        ]
        return "\n".join(lines)

    # ---------- Profiling ----------

    def get_shape_and_dtypes(self) -> str:
        self._require_data()
        return self._profile_summary()

    def get_missing_summary(self) -> str:
        self._require_data()
        missing = self.df.isna().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        summary = {
            col: f"{missing[col]} missing ({missing_pct[col]}%)"
            for col in self.df.columns if missing[col] > 0
        }
        if not summary:
            return "No missing values found in any column."
        return "Missing values by column:\n" + "\n".join(f"  - {k}: {v}" for k, v in summary.items())

    def get_column_stats(self, column: str) -> str:
        self._require_data()
        if column not in self.df.columns:
            return f"Column '{column}' not found. Available columns: {list(self.df.columns)}"
        col = self.df[column]
        if pd.api.types.is_numeric_dtype(col):
            desc = col.describe()
            skew = col.skew()
            return (
                f"Numeric column '{column}': count={desc['count']:.0f}, mean={desc['mean']:.2f}, "
                f"std={desc['std']:.2f}, min={desc['min']:.2f}, 25%={desc['25%']:.2f}, "
                f"median={desc['50%']:.2f}, 75%={desc['75%']:.2f}, max={desc['max']:.2f}, "
                f"skewness={skew:.2f} ({'right-skewed' if skew > 0.5 else 'left-skewed' if skew < -0.5 else 'roughly symmetric'})"
            )
        else:
            vc = col.value_counts(dropna=False).head(10)
            return f"Categorical/text column '{column}' — top values:\n" + "\n".join(
                f"  - {idx}: {count}" for idx, count in vc.items()
            )

    def get_value_counts(self, column: str) -> str:
        self._require_data()
        if column not in self.df.columns:
            return f"Column '{column}' not found."
        vc = self.df[column].value_counts(dropna=False)
        return f"Value counts for '{column}':\n" + "\n".join(f"  - {idx}: {count}" for idx, count in vc.items())

    # ---------- Cleaning ----------

    def standardize_categorical_casing(self, column: str) -> str:
        """Normalizes inconsistent casing (e.g. 'Electronics' / 'electronics' -> title case)."""
        self._require_data()
        if column not in self.df.columns:
            return f"Column '{column}' not found."
        before_unique = self.df[column].nunique(dropna=True)
        self.df[column] = self.df[column].astype(str).str.strip().str.title()
        after_unique = self.df[column].nunique(dropna=True)
        msg = (
            f"Standardized casing/whitespace in '{column}': "
            f"{before_unique} unique values -> {after_unique} unique values."
        )
        self.action_log.append(msg)
        return msg

    def drop_duplicate_rows(self) -> str:
        self._require_data()
        before = len(self.df)
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        after = len(self.df)
        msg = f"Dropped {before - after} duplicate rows ({before} -> {after} rows)."
        self.action_log.append(msg)
        return msg

    def impute_column(self, column: str, strategy: str) -> str:
        """strategy: one of 'mean', 'median', 'mode', 'drop_rows'."""
        self._require_data()
        if column not in self.df.columns:
            return f"Column '{column}' not found."

        missing_before = self.df[column].isna().sum()
        if missing_before == 0:
            return f"Column '{column}' has no missing values — nothing to impute."

        if strategy == "mean":
            if not pd.api.types.is_numeric_dtype(self.df[column]):
                return f"Cannot use 'mean' strategy on non-numeric column '{column}'."
            fill_value = self.df[column].mean()
            self.df[column] = self.df[column].fillna(fill_value)
            msg = f"Imputed {missing_before} missing values in '{column}' with mean ({fill_value:.2f})."
        elif strategy == "median":
            if not pd.api.types.is_numeric_dtype(self.df[column]):
                return f"Cannot use 'median' strategy on non-numeric column '{column}'."
            fill_value = self.df[column].median()
            self.df[column] = self.df[column].fillna(fill_value)
            msg = f"Imputed {missing_before} missing values in '{column}' with median ({fill_value:.2f})."
        elif strategy == "mode":
            fill_value = self.df[column].mode().iloc[0]
            self.df[column] = self.df[column].fillna(fill_value)
            msg = f"Imputed {missing_before} missing values in '{column}' with mode ({fill_value})."
        elif strategy == "drop_rows":
            before = len(self.df)
            self.df = self.df.dropna(subset=[column]).reset_index(drop=True)
            msg = f"Dropped {before - len(self.df)} rows with missing '{column}'."
        else:
            return f"Unknown strategy '{strategy}'. Use one of: mean, median, mode, drop_rows."

        self.action_log.append(msg)
        return msg

    # ---------- Outliers & stats ----------

    def detect_outliers_iqr(self, column: str) -> str:
        self._require_data()
        if column not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[column]):
            return f"'{column}' is not a numeric column in the dataset."
        col = self.df[column].dropna()
        q1, q3 = col.quantile(0.25), col.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = col[(col < lower) | (col > upper)]
        return (
            f"Outlier check for '{column}' (IQR method): {len(outliers)} outliers found "
            f"out of {len(col)} non-null values ({len(outliers)/len(col)*100:.1f}%). "
            f"Normal range: [{lower:.2f}, {upper:.2f}]. "
            f"Outlier range in data: [{outliers.min() if len(outliers) else 'n/a'}, "
            f"{outliers.max() if len(outliers) else 'n/a'}]."
        )

    def run_normality_test(self, column: str) -> str:
        self._require_data()
        if column not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[column]):
            return f"'{column}' is not a numeric column."
        col = self.df[column].dropna()
        sample = col if len(col) <= 5000 else col.sample(5000, random_state=42)
        stat, p_value = stats.shapiro(sample)
        conclusion = "appears normally distributed" if p_value > 0.05 else "does NOT appear normally distributed"
        return (
            f"Shapiro-Wilk normality test on '{column}': statistic={stat:.4f}, p-value={p_value:.4f}. "
            f"At alpha=0.05, the data {conclusion} (p {'>' if p_value > 0.05 else '<='} 0.05)."
        )

    def compute_correlation_matrix(self) -> str:
        self._require_data()
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return "Fewer than 2 numeric columns available — cannot compute correlations."
        corr = numeric_df.corr(numeric_only=True)
        # Report only the strongest pairs to keep this concise for the agent
        pairs = []
        cols = corr.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append((cols[i], cols[j], corr.iloc[i, j]))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        top = pairs[:8]
        lines = [f"  - {a} vs {b}: r={r:.3f}" for a, b, r in top]
        return "Strongest correlations among numeric columns:\n" + "\n".join(lines)

    # ---------- Charts ----------

    def _save_current_fig(self, title: str):
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png", dpi=110)
        plt.close()
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        self.charts.append({"title": title, "image_base64": b64})

    def generate_histogram(self, column: str) -> str:
        self._require_data()
        if column not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[column]):
            return f"'{column}' is not a numeric column — cannot make a histogram."
        plt.figure(figsize=(6, 4))
        self.df[column].dropna().hist(bins=30, color="#4C72B0", edgecolor="white")
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Count")
        title = f"Histogram: {column}"
        self._save_current_fig(title)
        return f"Generated histogram for '{column}'. Chart is available in the UI."

    def generate_boxplot(self, column: str, group_by: str = None) -> str:
        self._require_data()
        if column not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[column]):
            return f"'{column}' is not a numeric column — cannot make a boxplot."
        plt.figure(figsize=(6, 4))
        if group_by and group_by in self.df.columns:
            self.df.boxplot(column=column, by=group_by)
            plt.title(f"{column} by {group_by}")
            plt.suptitle("")
        else:
            self.df.boxplot(column=column)
            plt.title(f"Boxplot of {column}")
        title = f"Boxplot: {column}" + (f" by {group_by}" if group_by else "")
        self._save_current_fig(title)
        return f"Generated boxplot for '{column}'" + (f" grouped by '{group_by}'" if group_by else "") + ". Chart is available in the UI."

    def generate_bar_chart(self, column: str) -> str:
        self._require_data()
        if column not in self.df.columns:
            return f"Column '{column}' not found."
        plt.figure(figsize=(6, 4))
        self.df[column].value_counts().head(15).plot(kind="bar", color="#55A868")
        plt.title(f"Value counts: {column}")
        plt.xticks(rotation=45, ha="right")
        title = f"Bar chart: {column}"
        self._save_current_fig(title)
        return f"Generated bar chart for '{column}'. Chart is available in the UI."

    def generate_scatter(self, column_x: str, column_y: str) -> str:
        self._require_data()
        for c in (column_x, column_y):
            if c not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[c]):
                return f"'{c}' is not a numeric column — cannot make a scatter plot."
        plt.figure(figsize=(6, 4))
        plt.scatter(self.df[column_x], self.df[column_y], alpha=0.4, color="#C44E52")
        plt.xlabel(column_x)
        plt.ylabel(column_y)
        plt.title(f"{column_y} vs {column_x}")
        title = f"Scatter: {column_x} vs {column_y}"
        self._save_current_fig(title)
        return f"Generated scatter plot of '{column_y}' vs '{column_x}'. Chart is available in the UI."

    def get_data_preview(self, n: int = 5) -> str:
        self._require_data()
        return self.df.head(n).to_string()

    def get_action_log(self) -> str:
        if not self.action_log:
            return "No actions taken yet."
        return "\n".join(f"{i+1}. {a}" for i, a in enumerate(self.action_log))
