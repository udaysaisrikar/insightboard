
import pandas as pd
import matplotlib.pyplot as plt

def load_dataset(file_path):
    """Load a CSV dataset."""
    df = pd.read_csv(file_path)
    return df

def preview_dataset(df, rows=5):
    """Display the first n rows of the dataset."""
    return df.head(rows)

def get_dataset_shape(df):
    """Return the number of rows and columns."""
    return df.shape


def get_dataset_summary(df):
    """Return an overall summary of the dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    return {
        "total_rows": df.shape[0],
        "total_columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(df.isnull().sum().sum()),
        "memory_usage": int(df.memory_usage(deep=True).sum())
    }


def get_column_info(df):
    """Return information about each dataset column."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    column_info = []

    for column in df.columns:
        column_info.append({
            "column_name": column,
            "data_type": str(df[column].dtype),
            "non_null_count": int(df[column].count()),
            "unique_values": int(df[column].nunique())
        })

    return column_info


def get_column_names(df):
    """Return all column names."""
    return df.columns.tolist()

def get_data_types(df):
    """Return data types of all columns."""
    return df.dtypes


def get_missing_values(df):
    """Return missing value counts for each column."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    missing_counts = df.isnull().sum()

    return {
        "missing_by_column": {
            column: int(count)
            for column, count in missing_counts.items()
        },
        "total_missing_values": int(missing_counts.sum())
    }


def get_unique_values(df, column, limit=100):
    """Return unique values from a selected column."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")

    unique_values = df[column].dropna().unique()

    return {
        "column_name": column,
        "total_unique_values": len(unique_values),
        "values": unique_values[:limit].tolist(),
        "truncated": len(unique_values) > limit
    }


def get_duplicate_count(df):
    """Return the number of duplicate rows."""
    return df.duplicated().sum()

def get_summary_statistics(df):
    """Return summary statistics for numerical columns."""
    return df.describe()


def calculate_statistics(df, column):
    """Calculate descriptive statistics for a numerical column."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if (
        not pd.api.types.is_numeric_dtype(df[column])
        or pd.api.types.is_bool_dtype(df[column])
    ):
        raise TypeError(
            f"Column '{column}' must contain numerical values."
        )

    series = df[column].dropna()

    if series.empty:
        raise ValueError(
            f"Column '{column}' contains no valid numerical values."
        )

    return {
        "column_name": column,
        "count": int(series.count()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "standard_deviation": float(series.std()),
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "sum": float(series.sum())
    }

def get_top_values(df, column, n=5, largest=True):
    """Return the top or bottom N rows based on a numerical column."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if (
        not pd.api.types.is_numeric_dtype(df[column])
        or pd.api.types.is_bool_dtype(df[column])
    ):
        raise TypeError(
            f"Column '{column}' must be numerical."
        )

    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("N must be a positive integer.")

    if not isinstance(largest, bool):
        raise TypeError("Largest must be True or False.")

    result = df.nlargest(n, column) if largest else df.nsmallest(n, column)

    return {
        "column_name": column,
        "count": len(result),
        "order": "largest" if largest else "smallest",
        "records": result.to_dict(orient="records")
    }


def filter_dataset(df, column, value, operator="=="):
    """Filter dataset using a validated condition."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    allowed_operators = {
        "==", "!=", ">", "<", ">=", "<="
    }

    if operator not in allowed_operators:
        raise ValueError("Unsupported operator.")

    if operator in {">", "<", ">=", "<="}:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"Operator '{operator}' requires a numeric column."
            )

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Comparison value must be numeric.")

    operations = {
        "==": lambda: df[df[column] == value],
        "!=": lambda: df[df[column] != value],
        ">": lambda: df[df[column] > value],
        "<": lambda: df[df[column] < value],
        ">=": lambda: df[df[column] >= value],
        "<=": lambda: df[df[column] <= value]
    }

    try:
        return operations[operator]()
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid filter condition: {error}") from error


def group_and_aggregate(df, group_column, aggregate_column, operation="sum"):
    """Group data and perform a validated aggregation."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if group_column not in df.columns:
        raise ValueError(f"Column '{group_column}' does not exist.")

    if aggregate_column not in df.columns:
        raise ValueError(f"Column '{aggregate_column}' does not exist.")

    allowed_operations = {"sum", "mean", "count", "min", "max"}

    if operation not in allowed_operations:
        raise ValueError("Unsupported aggregation operation.")

    if operation != "count":
        if not pd.api.types.is_numeric_dtype(df[aggregate_column]):
            raise TypeError(
                f"Operation '{operation}' requires a numeric column."
            )

    try:
        grouped = (
            df.groupby(group_column, dropna=False)[aggregate_column]
            .agg(operation)
            .reset_index(name="result")
        )

        return {
            "group_column": group_column,
            "aggregate_column": aggregate_column,
            "operation": operation,
            "results": grouped.to_dict(orient="records")
        }

    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Aggregation failed: {error}"
        ) from error


def sort_dataset(df, column, ascending=True):
    """Sort dataset based on a column."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    return df.sort_values(
        by=column,
        ascending=ascending
    )


def create_chart(df, chart_type, x_column, y_column=None, title=None):
    """Create a chart from dataset columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot create a chart from an empty dataset.")

    if x_column not in df.columns:
        raise ValueError(f"Column '{x_column}' does not exist.")

    if y_column is not None and y_column not in df.columns:
        raise ValueError(f"Column '{y_column}' does not exist.")

    allowed_chart_types = {
        "bar", "line", "scatter", "histogram", "pie"
    }

    if chart_type not in allowed_chart_types:
        raise ValueError("Unsupported chart type.")

    if chart_type == "histogram":
        if not pd.api.types.is_numeric_dtype(df[x_column]):
            raise TypeError("Histogram requires a numeric column.")

    elif chart_type == "pie":
        if y_column is None:
            raise ValueError("Pie chart requires a numeric y_column.")

        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise TypeError("Pie chart requires a numeric y_column.")

    elif chart_type in {"bar", "line", "scatter"}:
        if y_column is None:
            raise ValueError(f"{chart_type} chart requires a y_column.")

        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise TypeError("Y-axis column must be numeric.")

    chart_data = df.dropna(
        subset=[x_column] + ([y_column] if y_column else [])
    )

    if chart_data.empty:
        raise ValueError("No valid data available for chart creation.")

    fig, ax = plt.subplots(figsize=(10, 6))

    if chart_type == "bar":
        chart_data.groupby(x_column, dropna=False)[y_column].sum().plot(
            kind="bar", ax=ax
        )

    elif chart_type == "line":
        ax.plot(chart_data[x_column], chart_data[y_column])

    elif chart_type == "scatter":
        ax.scatter(chart_data[x_column], chart_data[y_column])

    elif chart_type == "histogram":
        ax.hist(chart_data[x_column], bins=20)

    elif chart_type == "pie":
        pie_data = chart_data.groupby(x_column)[y_column].sum()
        pie_data = pie_data[pie_data > 0]

        if pie_data.empty:
            raise ValueError("No positive values available for pie chart.")

        ax.pie(
            pie_data,
            labels=pie_data.index,
            autopct="%1.1f%%"
        )

    ax.set_title(title or f"{chart_type.title()} Chart")

    if chart_type != "pie":
        ax.set_xlabel(x_column)

    if chart_type in {"bar", "line", "scatter"}:
        ax.set_ylabel(y_column)

    fig.tight_layout()

    return fig


if __name__ == "__main__":
    file_path = "data/superstore.csv"

    df = load_dataset(file_path)

    print("Dataset loaded successfully!")
    print(preview_dataset(df, 3))

    print("\nDataset Shape:")
    print(get_dataset_shape(df))

    print("\nColumn Names:")
    print(get_column_names(df))

    print("\nData Types:")
    print(get_data_types(df))

    print("\nMissing Values:")
    print(get_missing_values(df))


    print("\nDuplicate Rows:")
    print(get_duplicate_count(df))

    print("\nSummary Statistics:")
    print(get_summary_statistics(df))

    print("\nSales Statistics:")
    print(calculate_statistics(df, "Sales"))

    print("\nProfit Statistics:")
    print(calculate_statistics(df, "Profit"))

    print("\nFiltered Dataset (Sales > 500):")
    print(filter_dataset(df, "Sales", 500, ">").head())
    print("\nFilter by Category:")
    print(filter_dataset(df, "Category", "Technology").head())

    print("\nFilter by Profit:")
    print(filter_dataset(df, "Profit", 0, "<").head())
    print("\nTotal Sales by Category:")

    print("\nTotal Sales by Category:")
    print(group_and_aggregate(df, "Category", "Sales", "sum"))

    print("\nAverage Profit by Region:")
    print(group_and_aggregate(df, "Region", "Profit", "mean"))
   
    print("\nTop 5 Sales Records:")
    print(sort_dataset(df, "Sales", ascending=False).head())

    print("\nDataset Summary:")
    print(get_dataset_summary(df))
    print("\nColumn Information:")
    for column in get_column_info(df):
        print(column)

    print("\nUnique Categories:")
    print(get_unique_values(df, "Category"))

    print("\nUnique Regions:")
    print(get_unique_values(df, "Region"))

    print("\nTop 5 Sales Records:")
    print(get_top_values(df, "Sales", n=5))

    print("\nTop 5 Profit Records:")
    print(get_top_values(df, "Profit", n=5))

    print("\nCreating Sales by Category Chart:")

    fig = create_chart(
        df,
        chart_type="bar",
        x_column="Category",
        y_column="Sales",
        title="Total Sales by Category"
    )

    plt.show()
    plt.close(fig)