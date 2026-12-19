
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from app.analyst import (
    preview_dataset,
    get_dataset_summary,
    get_summary_statistics,
    get_column_info,
    get_missing_values,
    filter_dataset,
    sort_dataset,
    group_and_aggregate,
    create_chart
)

# Page configuration
st.set_page_config(
    page_title="AI-Powered CSV Data Analyst",
    page_icon="📊",
    layout="wide"
)

# Application title
st.title("📊 AI-Powered CSV Data Analyst")
st.caption("Upload your CSV file and explore your dataset.")

# Initialize upload key
if "upload_key" not in st.session_state:
    st.session_state["upload_key"] = 0

# CSV uploader
uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"],
    key=f"csv_uploader_{st.session_state['upload_key']}"
)

if uploaded_file is not None:

    # Validate file extension
    if not uploaded_file.name.lower().endswith(".csv"):
        st.error("Please upload a CSV file.")
        st.stop()

    # Validate file size (10 MB maximum)
    if uploaded_file.size > 10 * 1024 * 1024:
        st.error("File size exceeds the 10 MB limit.")
        st.stop()

    try:
        # Load uploaded CSV
        df = pd.read_csv(uploaded_file)

        if df.empty or len(df.columns) == 0:
            st.error("The uploaded CSV contains no data.")
            st.stop()

        st.success("Dataset uploaded successfully!")
        # Reset Dataset
        if st.button("Reset Dataset", type="secondary"):

            st.session_state["upload_key"] += 1

            st.rerun()

        # Dataset Overview
        st.subheader("Dataset Overview")

        summary = get_dataset_summary(df)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Rows", summary["total_rows"])

        with col2:
            st.metric("Total Columns", summary["total_columns"])

        with col3:
            st.metric("Duplicate Rows", summary["duplicate_rows"])

        with col4:
            st.metric("Missing Values", summary["total_missing_values"])

        # Summary Statistics
        st.subheader("Summary Statistics")

        statistics = get_summary_statistics(df)

        st.dataframe(
            statistics,
            use_container_width=True
        )

        # Column Information
        st.subheader("Column Information")

        column_info = get_column_info(df)

        column_info_df = pd.DataFrame(column_info)

        st.dataframe(
            column_info_df,
            use_container_width=True,
            hide_index=True
        )

        # Missing Value Details
        st.subheader("Missing Value Details")

        missing_info = get_missing_values(df)

        missing_df = pd.DataFrame(
            list(missing_info["missing_by_column"].items()),
            columns=["Column Name", "Missing Values"]
        )

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True
        )

        # Basic Data Analysis
        st.subheader("Filter Dataset")

        selected_column = st.selectbox(
            "Select Column",
            df.columns
        )

        is_numeric = (
            pd.api.types.is_numeric_dtype(df[selected_column])
            and not pd.api.types.is_bool_dtype(df[selected_column])
        )

        if is_numeric:
            operators = ["==", "!=", ">", "<", ">=", "<="]
        else:
            operators = ["==", "!="]

        operator = st.selectbox(
            "Select Operator",
            operators
        )

        if is_numeric:
            value = st.number_input("Enter Value")
        else:
            value = st.text_input("Enter Value")

        if st.button("Apply Filter"):

            try:
                filtered_df = filter_dataset(
                    df,
                    selected_column,
                    value,
                    operator
                )

                st.success(
                    f"Found {len(filtered_df)} matching rows."
                )

                st.dataframe(
                    filtered_df,
                    use_container_width=True
                )

            except (ValueError, TypeError) as error:
                st.error(str(error))


        # Dataset Sorting
        st.subheader("Sort Dataset")

        sort_column = st.selectbox(
            "Select Column to Sort",
            df.columns,
            key="sort_column"
        )

        sort_order = st.radio(
            "Sort Order",
            ["Ascending", "Descending"],
            horizontal=True
        )

        if st.button("Sort Dataset"):

            try:
                sorted_df = sort_dataset(
                    df,
                    sort_column,
                    ascending=(sort_order == "Ascending")
                )

                st.success("Dataset sorted successfully!")

                st.dataframe(
                    sorted_df,
                    use_container_width=True
                )

            except (ValueError, TypeError) as error:
                st.error(str(error))

        # Grouping and Aggregation
        st.subheader("Group and Aggregate")

        group_column = st.selectbox(
            "Select Grouping Column",
            df.columns,
            key="group_column"
        )

        operation = st.selectbox(
            "Select Operation",
            ["sum", "mean", "count", "min", "max"]
        )

        if operation == "count":
            aggregate_columns = df.columns.tolist()

        else:
            aggregate_columns = [
                column for column in df.select_dtypes(include="number").columns
                if not pd.api.types.is_bool_dtype(df[column])
            ]

        aggregate_column = st.selectbox(
            "Select Column to Aggregate",
            aggregate_columns,
            key="aggregate_column"
        )

        if st.button("Run Aggregation"):

            try:
                result = group_and_aggregate(
                    df,
                    group_column,
                    aggregate_column,
                    operation
                )

                result_df = pd.DataFrame(result["results"])

                st.success("Aggregation completed successfully!")

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True
                )

            except (ValueError, TypeError) as error:
                st.error(str(error))



        # Chart Visualization
        st.subheader("Data Visualization")

        chart_type = st.selectbox(
            "Select Chart Type",
            ["bar", "line", "scatter", "histogram", "pie"]
        )

        # Identify numerical columns
        numeric_columns = [
            column
            for column in df.columns
            if (
                pd.api.types.is_numeric_dtype(df[column])
                and not pd.api.types.is_bool_dtype(df[column])
            )
        ]

        # Histogram requires only one numerical column
        if chart_type == "histogram":

            if chart_type != "histogram" and not numeric_columns:
                st.warning(
                    "No numerical columns available for histogram."
                )

            else:
                x_column = st.selectbox(
                    "Select Numerical Column",
                    numeric_columns,
                    key="histogram_x"
                )

                y_column = None

        # Other charts require a numerical Y-axis
        else:

            if not numeric_columns:
                st.warning(
                    "No numerical columns available for visualization."
                )

            else:
                x_column = st.selectbox(
                    "Select X-axis Column",
                    df.columns,
                    key="chart_x"
                )

                y_column = st.selectbox(
                    "Select Y-axis Column",
                    numeric_columns,
                    key="chart_y"
                )

        chart_title = st.text_input(
            "Chart Title",
            value=f"{chart_type.title()} Chart"
        )

        if st.button("Generate Chart"):

            if chart_type != "histogram" and not numeric_columns:
                st.error("A numerical column is required.")

            else:
                try:
                    fig = create_chart(
                        df,
                        chart_type=chart_type,
                        x_column=x_column,
                        y_column=y_column,
                        title=chart_title
                    )

                    st.pyplot(fig)

                    plt.close(fig)

                except (ValueError, TypeError) as error:
                    st.error(f"Unable to generate chart: {error}")

                except Exception as error:
                    st.error(
                        f"Unexpected chart error: {error}"
                    )

        # Dataset preview
        st.subheader("Dataset Preview")
        st.dataframe(
            preview_dataset(df, rows=5),
            use_container_width=True
        )


    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty.")

    except pd.errors.ParserError:
        st.error("Unable to parse the CSV. Please check its format.")
        # Pandas cannot properly interpret the CSV structure.

    except UnicodeDecodeError:
        st.error("Unable to decode the file. Please check its encoding.")

    except Exception as error:
        st.error(f"An unexpected error occurred: {error}")
