"""
tools.py
---------
Wraps EDASession methods as LangChain StructuredTool objects the agent can
call. Each tool has a clear docstring/description — this is what the LLM
reads to decide which tool fits a given step of its reasoning, so the
descriptions are deliberately specific about when to use each one.
"""

from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from eda_session import EDASession


def build_tools(session: EDASession) -> list:
    tools = []

    class NoArgs(BaseModel):
        pass

    tools.append(StructuredTool.from_function(
        func=session.get_shape_and_dtypes,
        name="get_shape_and_dtypes",
        description="Get the dataset's row/column count and each column's data type. Always a good first step.",
        args_schema=NoArgs,
    ))

    tools.append(StructuredTool.from_function(
        func=session.get_missing_summary,
        name="get_missing_summary",
        description="Get a summary of missing values per column, with counts and percentages. Use early to decide what needs cleaning.",
        args_schema=NoArgs,
    ))

    class ColumnArg(BaseModel):
        column: str = Field(description="The exact column name to analyze.")

    tools.append(StructuredTool.from_function(
        func=session.get_column_stats,
        name="get_column_stats",
        description="Get descriptive statistics for one column: mean/median/std/skewness for numeric columns, or top value counts for categorical columns.",
        args_schema=ColumnArg,
    ))

    tools.append(StructuredTool.from_function(
        func=session.get_value_counts,
        name="get_value_counts",
        description="Get the full value counts (including missing) for a specific column. Useful for spotting inconsistent casing or unexpected categories.",
        args_schema=ColumnArg,
    ))

    tools.append(StructuredTool.from_function(
        func=session.standardize_categorical_casing,
        name="standardize_categorical_casing",
        description="Fix inconsistent casing/whitespace in a categorical column (e.g. 'Electronics' vs 'electronics' becomes one consistent value). Use this when get_value_counts reveals near-duplicate categories.",
        args_schema=ColumnArg,
    ))

    tools.append(StructuredTool.from_function(
        func=session.drop_duplicate_rows,
        name="drop_duplicate_rows",
        description="Remove exact duplicate rows from the dataset. Use when get_shape_and_dtypes or profiling reveals duplicates.",
        args_schema=NoArgs,
    ))

    class ImputeArgs(BaseModel):
        column: str = Field(description="The column with missing values to fill.")
        strategy: str = Field(description="Imputation strategy: 'mean', 'median', 'mode', or 'drop_rows'. Use median for skewed numeric data, mean for roughly symmetric numeric data, mode for categorical data, and drop_rows if the missing rate is very low.")

    tools.append(StructuredTool.from_function(
        func=session.impute_column,
        name="impute_column",
        description="Handle missing values in a specific column using the given strategy. Only use after get_missing_summary shows this column actually has missing values.",
        args_schema=ImputeArgs,
    ))

    tools.append(StructuredTool.from_function(
        func=session.detect_outliers_iqr,
        name="detect_outliers_iqr",
        description="Detect outliers in a numeric column using the IQR method. Use this on numeric columns to check for extreme values before deciding whether to investigate further.",
        args_schema=ColumnArg,
    ))

    tools.append(StructuredTool.from_function(
        func=session.run_normality_test,
        name="run_normality_test",
        description="Run a Shapiro-Wilk normality test on a numeric column to check if it's normally distributed. Useful before deciding which statistical methods or visualizations are appropriate.",
        args_schema=ColumnArg,
    ))

    tools.append(StructuredTool.from_function(
        func=session.compute_correlation_matrix,
        name="compute_correlation_matrix",
        description="Compute correlations between all numeric columns and return the strongest relationships. Use this to find which numeric variables move together.",
        args_schema=NoArgs,
    ))

    tools.append(StructuredTool.from_function(
        func=session.generate_histogram,
        name="generate_histogram",
        description="Generate and display a histogram for a numeric column, showing its distribution shape. Use after identifying an interesting numeric column (e.g. one that's skewed or has outliers).",
        args_schema=ColumnArg,
    ))

    class BoxplotArgs(BaseModel):
        column: str = Field(description="The numeric column to plot.")
        group_by: Optional[str] = Field(default=None, description="Optional categorical column to group the boxplot by, to compare distributions across groups.")

    tools.append(StructuredTool.from_function(
        func=session.generate_boxplot,
        name="generate_boxplot",
        description="Generate and display a boxplot for a numeric column, optionally grouped by a categorical column. Good for visually confirming outliers or comparing groups.",
        args_schema=BoxplotArgs,
    ))

    tools.append(StructuredTool.from_function(
        func=session.generate_bar_chart,
        name="generate_bar_chart",
        description="Generate and display a bar chart of value counts for a column (works for categorical columns). Use to visualize category distributions.",
        args_schema=ColumnArg,
    ))

    class ScatterArgs(BaseModel):
        column_x: str = Field(description="Numeric column for the x-axis.")
        column_y: str = Field(description="Numeric column for the y-axis.")

    tools.append(StructuredTool.from_function(
        func=session.generate_scatter,
        name="generate_scatter",
        description="Generate and display a scatter plot between two numeric columns to visually inspect their relationship. Use after compute_correlation_matrix identifies an interesting pair.",
        args_schema=ScatterArgs,
    ))

    class PreviewArgs(BaseModel):
        n: int = Field(default=5, description="Number of rows to preview.")

    tools.append(StructuredTool.from_function(
        func=session.get_data_preview,
        name="get_data_preview",
        description="Get a preview of the first few rows of the current dataset (reflecting any cleaning already applied).",
        args_schema=PreviewArgs,
    ))

    return tools
