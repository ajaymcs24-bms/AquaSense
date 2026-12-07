
"""
AquaSense Dynamic CSV Intelligence Engine

Supports datasets with any number of columns.
Automatically discovers numerical parameters, metadata,
locations, dates, statistics, outliers and relationships.
"""

import re
import numpy as np
import pandas as pd


# --------------------------------------------------
# COLUMN RECOGNITION
# --------------------------------------------------

LOCATION_ALIASES = {
    "state": ["state", "state_name", "province"],
    "district": ["district", "district_name"],
    "block": ["block", "taluk", "tehsil", "sub_district"],
    "village": ["village", "gram_panchayat", "panchayat"],
    "source": ["water_source", "source_type", "source"],
}

DATE_ALIASES = [
    "date", "sample_date", "collection_date",
    "sampling_date", "test_date", "created_at"
]

TARGET_ALIASES = [
    "potability", "potable", "target", "label",
    "class", "water_quality_class"
]

ID_ALIASES = [
    "id", "sample_id", "record_id", "station_id",
    "well_id", "serial_number", "s_no"
]

UNIT_PATTERN = re.compile(
    r"(\(|\[)\s*(mg/?l|ug/?l|µg/?l|ppm|ppb|ntu|"
    r"us/cm|µs/cm|ms/cm|°c|celsius|ph|%)\s*(\)|\])",
    re.IGNORECASE
)


def clean_name(name):
    """Normalize a column name for matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def find_metadata_columns(df):
    """Identify known location, date, target and ID columns."""

    normalized = {
        column: clean_name(column)
        for column in df.columns
    }

    metadata = {
        "location_columns": {},
        "date_columns": [],
        "target_columns": [],
        "id_columns": [],
    }

    for column, name in normalized.items():

        for category, aliases in LOCATION_ALIASES.items():
            if name in aliases:
                metadata["location_columns"][category] = column

        if name in DATE_ALIASES or "sample_date" in name:
            metadata["date_columns"].append(column)

        if name in TARGET_ALIASES:
            metadata["target_columns"].append(column)

        if name in ID_ALIASES or name.endswith("_id"):
            metadata["id_columns"].append(column)

    return metadata


def extract_unit(column_name):
    """Extract a unit only when it is explicitly present in the name."""

    match = UNIT_PATTERN.search(str(column_name))

    if match:
        return match.group(2)

    return None


# --------------------------------------------------
# NUMERICAL PARAMETER DISCOVERY
# --------------------------------------------------

def discover_numeric_parameters(df, metadata):
    """
    Discover numeric measurement columns dynamically.

    Excludes recognized IDs, targets, dates and geographic
    coordinates from water-parameter analysis.
    """

    excluded = set(metadata["id_columns"])
    excluded.update(metadata["target_columns"])
    excluded.update(metadata["date_columns"])

    for column in df.columns:
        name = clean_name(column)

        if name in {
            "latitude", "longitude", "lat", "lon",
            "year", "month", "day", "pincode", "pin_code"
        }:
            excluded.add(column)

    parameters = []
    non_numeric = []

    for column in df.columns:

        if column in excluded:
            continue

        converted = pd.to_numeric(df[column], errors="coerce")

        non_empty = df[column].notna().sum()

        if non_empty == 0:
            continue

        numeric_count = converted.notna().sum()
        numeric_ratio = numeric_count / non_empty

        # Require at least 70% of non-empty values to be numeric.
        if numeric_ratio >= 0.70:

            parameters.append({
                "column": column,
                "numeric_values": converted,
                "unit": extract_unit(column),
                "numeric_ratio": round(float(numeric_ratio), 3)
            })

        else:
            non_numeric.append(column)

    return parameters, non_numeric


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

def safe_number(value):
    """Convert NumPy/Pandas numbers into JSON-safe values."""

    if pd.isna(value):
        return None

    value = float(value)

    if not np.isfinite(value):
        return None

    return round(value, 4)


def calculate_parameter_statistics(series):
    """Calculate statistics for one discovered parameter."""

    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "valid_count": 0,
            "missing_count": int(series.isna().sum())
        }

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = values[
        (values < lower_bound) |
        (values > upper_bound)
    ]

    return {
        "valid_count": int(values.count()),
        "missing_count": int(series.isna().sum()),
        "mean": safe_number(values.mean()),
        "median": safe_number(values.median()),
        "minimum": safe_number(values.min()),
        "maximum": safe_number(values.max()),
        "standard_deviation": safe_number(values.std()),
        "q1": safe_number(q1),
        "q3": safe_number(q3),
        "iqr": safe_number(iqr),
        "outlier_count": int(outliers.count()),
        "outlier_percentage": safe_number(
            outliers.count() / len(values) * 100
        ),
        "unique_values": int(values.nunique())
    }


# --------------------------------------------------
# CORRELATION ANALYSIS
# --------------------------------------------------

def calculate_correlations(df, parameter_columns):
    """
    Find strong numerical relationships.

    Correlation does not establish causation.
    """

    if len(parameter_columns) < 2:
        return []

    numeric_df = df[parameter_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    correlation = numeric_df.corr(method="pearson")

    relationships = []

    columns = list(correlation.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            value = correlation.iloc[i, j]

            if pd.isna(value):
                continue

            relationships.append({
                "parameter_1": columns[i],
                "parameter_2": columns[j],
                "correlation": safe_number(value),
                "strength": (
                    "strong" if abs(value) >= 0.70
                    else "moderate" if abs(value) >= 0.40
                    else "weak"
                )
            })

    relationships.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True
    )

    return relationships[:100]


# --------------------------------------------------
# LOCATION ANALYSIS
# --------------------------------------------------

def calculate_location_summary(df, parameter_columns, location_columns):

    output = {}

    for level in ["state", "district", "block", "village"]:

        location_column = location_columns.get(level)

        if not location_column:
            continue

        grouped = df.groupby(
            location_column,
            dropna=True
        )

        records = []

        for location, group in grouped:

            item = {
                "location": str(location),
                "record_count": int(len(group)),
                "parameters": {}
            }

            for parameter in parameter_columns:

                values = pd.to_numeric(
                    group[parameter],
                    errors="coerce"
                ).dropna()

                if not values.empty:
                    item["parameters"][parameter] = {
                        "mean": safe_number(values.mean()),
                        "minimum": safe_number(values.min()),
                        "maximum": safe_number(values.max()),
                        "valid_count": int(values.count())
                    }

            records.append(item)

        output[level] = records

    return output


# --------------------------------------------------
# HISTORICAL TREND ANALYSIS
# --------------------------------------------------

def calculate_time_trends(
    df,
    parameter_columns,
    date_columns,
    location_columns
):

    trends = {}

    if not date_columns:
        return trends

    date_column = date_columns[0]

    working = df.copy()

    working["_aquasense_date"] = pd.to_datetime(
        working[date_column],
        errors="coerce"
    )

    working = working.dropna(subset=["_aquasense_date"])

    if working.empty:
        return trends

    working["_aquasense_year"] = (
        working["_aquasense_date"].dt.year
    )

    state_column = location_columns.get("state")

    for parameter in parameter_columns:

        working_parameter = pd.to_numeric(
            working[parameter],
            errors="coerce"
        )

        temp = working.copy()
        temp["_aquasense_value"] = working_parameter

        grouping = ["_aquasense_year"]

        if state_column:
            grouping.insert(0, state_column)

        grouped = (
            temp.groupby(grouping)["_aquasense_value"]
            .agg(["mean", "count"])
            .reset_index()
        )

        trends[parameter] = []

        for _, row in grouped.iterrows():

            record = {
                "year": int(row["_aquasense_year"]),
                "average": safe_number(row["mean"]),
                "record_count": int(row["count"])
            }

            if state_column:
                record["state"] = str(row[state_column])

            trends[parameter].append(record)

    return trends


# --------------------------------------------------
# MAIN DYNAMIC ANALYSIS
# --------------------------------------------------

def analyze_dynamic_dataset(df):

    if df is None or df.empty:
        raise ValueError("The uploaded CSV contains no records.")

    if len(df.columns) < 2:
        raise ValueError("The CSV must contain at least two columns.")

    metadata = find_metadata_columns(df)

    discovered, non_numeric = discover_numeric_parameters(
        df,
        metadata
    )

    parameter_columns = [
        item["column"] for item in discovered
    ]

    statistics = {}
    missing_values = {}
    units = {}

    for item in discovered:

        column = item["column"]

        statistics[column] = calculate_parameter_statistics(
            item["numeric_values"]
        )

        missing_values[column] = int(
            df[column].isna().sum()
        )

        units[column] = item["unit"]

    correlations = calculate_correlations(
        df,
        parameter_columns
    )

    location_summary = calculate_location_summary(
        df,
        parameter_columns,
        metadata["location_columns"]
    )

    trends = calculate_time_trends(
        df,
        parameter_columns,
        metadata["date_columns"],
        metadata["location_columns"]
    )

    return {
        "engine": "AquaSense Dynamic CSV Intelligence",
        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),
        "numeric_parameter_count": len(parameter_columns),
        "numeric_parameters": parameter_columns,
        "non_numeric_columns": non_numeric,
        "parameter_units": units,
        "parameter_statistics": statistics,
        "missing_values": missing_values,
        "location_columns": metadata["location_columns"],
        "date_columns": metadata["date_columns"],
        "target_columns": metadata["target_columns"],
        "id_columns": metadata["id_columns"],
        "correlations": correlations,
        "location_summary": location_summary,
        "historical_trends": trends,
        "data_quality": {
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_cells": int(df.isna().sum().sum()),
            "complete_rows": int(df.dropna().shape[0])
        }
    }
