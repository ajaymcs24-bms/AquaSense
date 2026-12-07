import json
import logging
import sqlite3
import uuid
from functools import wraps
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import Config
from health_risk_engine import build_health_assessment
from ai_interpreter import generate_ai_report

from flask import (
    Flask, abort, flash, redirect,
    render_template, request, session, url_for
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from werkzeug.security import (
    check_password_hash,
    generate_password_hash
)
from werkzeug.utils import secure_filename


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

app = Flask(__name__)
app.config.from_object(Config)

app.logger.setLevel(logging.INFO)

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]

TARGET = "Potability"


for folder in [
    app.config["DATABASE"].parent,
    app.config["UPLOAD_FOLDER"],
    app.config["MODEL_FOLDER"],
    app.config["REPORT_FOLDER"]
]:
    Path(folder).mkdir(parents=True, exist_ok=True)


# ==================================================
# DATABASE CONNECTION
# ==================================================

@contextmanager
def get_db():

    connection = sqlite3.connect(
        app.config["DATABASE"]
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

def init_db():

    with get_db() as connection:

        connection.executescript("""

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Uploaded',
                result_json TEXT,
                ai_report_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                model_path TEXT,
                model_name TEXT,
                training_report_id INTEGER,
                trained_at TIMESTAMP,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            );

        """)


init_db()


# ==================================================
# AUTHENTICATION
# ==================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash(
                "Please log in to continue.",
                "warning"
            )

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# ==================================================
# FILE VALIDATION
# ==================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in app.config["ALLOWED_EXTENSIONS"]
    )


# ==================================================
# MACHINE LEARNING MODEL
# ==================================================

def make_model():

    return Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        )

    ])


# ==================================================
# DATA VALIDATION
# ==================================================

def clean_features(frame):

    missing_columns = [
        column for column in FEATURES
        if column not in frame.columns
    ]

    if missing_columns:

        raise ValueError(
            "CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    data = frame[FEATURES].copy()

    for column in FEATURES:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    valid_rows = ~data.isna().all(axis=1)

    data = data.loc[valid_rows]

    if data.empty:

        raise ValueError(
            "No usable water-quality records found."
        )

    return data


# ==================================================
# DATASET STATISTICS
# ==================================================

def summarize_dataset(frame):

    missing_values = {}
    parameter_statistics = {}
    outlier_counts = {}

    for column in FEATURES:

        series = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

        missing_values[column] = int(
            series.isna().sum()
        )

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if pd.notna(iqr):

            outliers = int(
                (
                    (series < q1 - 1.5 * iqr)
                    |
                    (series > q3 + 1.5 * iqr)
                ).sum()
            )

        else:
            outliers = 0

        outlier_counts[column] = outliers

        parameter_statistics[column] = {

            "mean": round(float(series.mean()), 3)
            if series.notna().any() else "—",

            "median": round(float(series.median()), 3)
            if series.notna().any() else "—",

            "minimum": round(float(series.min()), 3)
            if series.notna().any() else "—",

            "maximum": round(float(series.max()), 3)
            if series.notna().any() else "—",

            "missing": missing_values[column]

        }

    return (
        missing_values,
        parameter_statistics,
        outlier_counts
    )


# ==================================================
# BUILD ANALYSIS RESULT
# ==================================================

def build_result(
    frame,
    predictions,
    probabilities,
    mode,
    metrics=None,
    training_records=0,
    testing_records=0
):

    (
        missing_values,
        parameter_statistics,
        outlier_counts
    ) = summarize_dataset(frame)

    potable_count = int(
        np.sum(predictions == 1)
    )

    not_potable_count = int(
        np.sum(predictions == 0)
    )

    total = len(predictions)

    prediction_preview = []

    for index, prediction in enumerate(predictions[:10]):

        prediction_preview.append({

            "record": index + 1,

            "prediction":
                "Potable"
                if int(prediction) == 1
                else "Not potable",

            "probability": round(
                float(probabilities[index]) * 100,
                2
            )

        })

    if mode == "training":

        interpretation = (
            "The Random Forest model was trained using "
            "labelled water-quality data and evaluated "
            "on a separate test dataset."
        )

        recommendations = [

            "Review model evaluation metrics.",

            "Check missing and unusual parameter values.",

            "Validate model predictions using independent "
            "datasets and certified laboratory testing."

        ]

    else:

        interpretation = (
            f"The previously trained model classified "
            f"{total} records: {potable_count} predicted "
            f"potable and {not_potable_count} predicted "
            f"not potable."
        )

        recommendations = [

            "Treat predictions as screening estimates.",

            "Investigate concerning parameter readings.",

            "Confirm results through certified laboratory testing."

        ]

    return {

        "mode": mode,

        "ml_status": "completed",

        "model_name": "Random Forest Classifier",

        "total_records": int(total),

        "original_records": int(len(frame)),

        "potable_count": potable_count,

        "not_potable_count": not_potable_count,

        "total_missing": int(
            sum(missing_values.values())
        ),

        "missing_values": missing_values,

        "parameter_statistics": parameter_statistics,

        "outlier_counts": outlier_counts,

        "prediction_preview": prediction_preview,

        "metrics": metrics,

        "training_records": int(training_records),

        "testing_records": int(testing_records),

        "duplicate_rows": int(
            frame.duplicated().sum()
        ),

        "interpretation": interpretation,

        "recommendations": recommendations

    }


# ==================================================
# DYNAMIC DATASET ANALYSIS
# ==================================================

def build_dynamic_only_result(frame, reason):

    numeric_columns = []

    parameter_statistics = {}
    missing_values = {}
    outlier_counts = {}

    excluded_terms = [
        "id",
        "date",
        "time",
        "year",
        "month",
        "latitude",
        "longitude",
        "postal",
        "zip",
        "phone"
    ]

    for column in frame.columns:

        numeric_series = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

        non_missing_count = int(
            numeric_series.notna().sum()
        )

        column_lower = str(column).strip().lower()

        if (
            column_lower == TARGET.lower()
            or any(
                term in column_lower
                for term in excluded_terms
            )
        ):
            continue

        if non_missing_count == 0:
            continue

        numeric_columns.append(column)

        series = numeric_series
        missing_values[column] = int(series.isna().sum())

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if pd.notna(iqr):

            outliers = int(
                (
                    (series < q1 - 1.5 * iqr)
                    |
                    (series > q3 + 1.5 * iqr)
                ).sum()
            )

        else:
            outliers = 0

        outlier_counts[column] = outliers

        parameter_statistics[column] = {

            "count": int(series.count()),

            "mean": round(float(series.mean()), 3),

            "median": round(float(series.median()), 3),

            "minimum": round(float(series.min()), 3),

            "maximum": round(float(series.max()), 3),

            "std": (
                round(float(series.std()), 3)
                if series.count() > 1 else None
            ),

            "q1": (
                round(float(q1), 3)
                if pd.notna(q1) else None
            ),

            "q3": (
                round(float(q3), 3)
                if pd.notna(q3) else None
            ),

            "missing": missing_values[column],

            "outlier_count": outliers

        }

    if not numeric_columns:

        raise ValueError(
            "No usable numeric water-quality columns "
            "were found in the uploaded CSV."
        )

    return {

        "mode": "dynamic_analysis",

        "ml_status": "skipped",

        "ml_message": reason,

        "model_name": None,

        "total_records": int(len(frame)),

        "original_records": int(len(frame)),

        "total_columns": int(len(frame.columns)),

        "duplicate_rows": int(frame.duplicated().sum()),

        "total_missing": int(frame.isna().sum().sum()),

        "missing_values": missing_values,

        "parameter_statistics": parameter_statistics,

        "outlier_counts": outlier_counts,

        "numeric_parameters": [
            str(column) for column in numeric_columns
        ],

        "potable_count": None,

        "not_potable_count": None,

        "metrics": None,

        "prediction_preview": [],

        "training_records": 0,

        "testing_records": 0,

        "interpretation": (
            "The uploaded dataset was analysed statistically. "
            "Machine-learning classification was skipped because "
            "the required training features or labels were unavailable."
        ),

        "recommendations": [

            "Review the parameter statistics and missing-value summary.",

            "Confirm parameter names and measurement units before "
            "comparing with standards.",

            "Use suitable laboratory testing to confirm water quality."

        ]

    }
# ==================================================
# DYNAMIC CHART DATA
# ==================================================

def build_chart_data(frame, parameter_statistics, result):

    distributions = {}
    missing_labels = []
    missing_counts = []
    missing_percentages = []

    numeric_columns = list(parameter_statistics.keys())

    for column in numeric_columns:

        if column not in frame.columns:
            continue

        values = pd.to_numeric(
            frame[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        unique_count = int(values.nunique())

        bin_count = min(10, max(1, unique_count))

        counts, edges = np.histogram(
            values,
            bins=bin_count
        )

        distributions[str(column)] = {
            "labels": [
                (
                    f"{edges[i]:.2f} - "
                    f"{edges[i + 1]:.2f}"
                )
                for i in range(len(edges) - 1)
            ],
            "values": [
                int(value) for value in counts
            ]
        }

        missing = int(
            pd.to_numeric(
                frame[column],
                errors="coerce"
            ).isna().sum()
        )

        missing_labels.append(str(column))
        missing_counts.append(missing)

        missing_percentages.append(
            round(
                missing / max(len(frame), 1) * 100,
                2
            )
        )

    # Correlation matrix
    correlation_columns = [
        column
        for column in numeric_columns
        if column in frame.columns
    ][:15]

    correlation_matrix = []

    if len(correlation_columns) >= 2:

        numeric_frame = frame[
            correlation_columns
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        correlation = numeric_frame.corr(
            method="pearson"
        )

        for row_name in correlation_columns:

            row_values = []

            for column_name in correlation_columns:

                value = correlation.loc[
                    row_name,
                    column_name
                ]

                row_values.append(
                    round(float(value), 3)
                    if pd.notna(value)
                    else None
                )

            correlation_matrix.append(row_values)

    # Prediction distribution
    prediction_distribution = None

    if (
        result.get("ml_status") == "completed"
        and result.get("potable_count") is not None
        and result.get("not_potable_count") is not None
    ):

        prediction_distribution = {
            "labels": [
                "Predicted potable",
                "Predicted not potable"
            ],
            "values": [
                int(result["potable_count"]),
                int(result["not_potable_count"])
            ]
        }

    return {

        "parameter_names": list(distributions.keys()),

        "parameter_distributions": distributions,

        "missing_values": {
            "labels": missing_labels,
            "counts": missing_counts,
            "percentages": missing_percentages
        },

        "correlation": {
            "labels": [
                str(column)
                for column in correlation_columns
            ],
            "matrix": correlation_matrix
        },

        "prediction_distribution": prediction_distribution

    }


# ==================================================
# TRAIN MODEL OR MAKE PREDICTIONS
# ==================================================

def analyze_csv(csv_path, user_id, report_id):

    frame = pd.read_csv(csv_path)

    if frame.empty:
        raise ValueError("Uploaded CSV contains no data.")

    if len(frame.columns) == 0:
        raise ValueError("Uploaded CSV has no columns.")

    labels_present = TARGET in frame.columns

    with get_db() as connection:

        model_record = connection.execute(
            """
            SELECT *
            FROM user_models
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()

    missing_feature_columns = [
        column
        for column in FEATURES
        if column not in frame.columns
    ]

    # If the CSV does not contain the nine model features,
    # perform statistical analysis without ML predictions.

    if missing_feature_columns:

        reason = (
            "The uploaded CSV does not contain all nine "
            "features required by the existing Random Forest "
            "model. Statistical analysis was performed "
            "without making ML predictions."
        )

        return build_dynamic_only_result(
            frame,
            reason
        )

    features = clean_features(frame)

    # ------------------------------------------------
    # TRAINING: LABELLED CSV
    # ------------------------------------------------

    if labels_present:

        labels = pd.to_numeric(
            frame.loc[features.index, TARGET],
            errors="coerce"
        )

        valid = labels.isin([0, 1])

        features = features.loc[valid]
        labels = labels.loc[valid].astype(int)

        if len(features) < 10:

            return build_dynamic_only_result(
                frame,
                "At least 10 valid labelled records "
                "are required for model training."
            )

        if labels.nunique() != 2:

            return build_dynamic_only_result(
                frame,
                "The Potability column must contain "
                "both 0 and 1 for model training."
            )

        class_counts = labels.value_counts()

        if class_counts.min() < 2:

            return build_dynamic_only_result(
                frame,
                "Each Potability class requires at least "
                "two records for stratified training."
            )

        try:

            x_train, x_test, y_train, y_test = train_test_split(
                features,
                labels,
                test_size=0.2,
                random_state=42,
                stratify=labels
            )

        except ValueError as error:

            return build_dynamic_only_result(
                frame,
                "The dataset could not be split for model "
                "evaluation: " + str(error)
            )

        evaluation_model = make_model()

        evaluation_model.fit(
            x_train,
            y_train
        )

        test_predictions = evaluation_model.predict(
            x_test
        )

        metrics = {

            "accuracy": round(
                accuracy_score(
                    y_test,
                    test_predictions
                ) * 100,
                2
            ),

            "precision": round(
                precision_score(
                    y_test,
                    test_predictions,
                    zero_division=0
                ) * 100,
                2
            ),

            "recall": round(
                recall_score(
                    y_test,
                    test_predictions,
                    zero_division=0
                ) * 100,
                2
            ),

            "f1_score": round(
                f1_score(
                    y_test,
                    test_predictions,
                    zero_division=0
                ) * 100,
                2
            )

        }

        final_model = make_model()

        final_model.fit(
            features,
            labels
        )

        model_path = (
            Path(app.config["MODEL_FOLDER"])
            / f"user_{user_id}_model.joblib"
        )

        joblib.dump(
            final_model,
            model_path
        )

        predictions = final_model.predict(features)

        probabilities = final_model.predict_proba(
            features
        )[:, list(final_model.classes_).index(1)]

        result = build_result(
            frame.loc[features.index],
            predictions,
            probabilities,
            "training",
            metrics,
            len(x_train),
            len(x_test)
        )

        with get_db() as connection:

            connection.execute(
                """
                INSERT INTO user_models (
                    user_id,
                    model_path,
                    model_name,
                    training_report_id,
                    trained_at
                )

                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)

                ON CONFLICT(user_id)
                DO UPDATE SET

                    model_path = excluded.model_path,

                    model_name = excluded.model_name,

                    training_report_id =
                        excluded.training_report_id,

                    trained_at = CURRENT_TIMESTAMP

                """,
                (
                    user_id,
                    str(model_path),
                    "Random Forest Classifier",
                    report_id
                )
            )

    # ------------------------------------------------
    # PREDICTION: UNLABELLED CSV
    # ------------------------------------------------

    else:

        if (
            not model_record
            or not model_record["model_path"]
            or not Path(model_record["model_path"]).exists()
        ):

            return build_dynamic_only_result(
                frame,
                "No trained model was found for this user. "
                "Statistical analysis was completed without "
                "ML predictions."
            )

        model = joblib.load(
            model_record["model_path"]
        )

        try:

            predictions = model.predict(features)

            probabilities = model.predict_proba(
                features
            )[:, list(model.classes_).index(1)]

        except Exception as error:

            return build_dynamic_only_result(
                frame,
                "The saved model could not process this dataset: "
                + str(error)
            )

        result = build_result(
            frame.loc[features.index],
            predictions,
            probabilities,
            "prediction"
        )

    # ------------------------------------------------
    # DYNAMIC STATISTICS FOR ALL ELIGIBLE NUMERIC COLUMNS
    # ------------------------------------------------

    dynamic_result = build_dynamic_only_result(
        frame,
        ""
    )

    result["parameter_statistics"] = (
        dynamic_result["parameter_statistics"]
    )

    result["missing_values"] = (
        dynamic_result["missing_values"]
    )

    result["outlier_counts"] = (
        dynamic_result["outlier_counts"]
    )

    result["numeric_parameters"] = (
        dynamic_result["numeric_parameters"]
    )

    result["total_missing"] = (
        dynamic_result["total_missing"]
    )

    result["total_columns"] = (
        dynamic_result["total_columns"]
    )

    return result
# ==================================================
# HOME
# ==================================================

@app.route("/")
def home():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return render_template("index.html")


# ==================================================
# REGISTER
# ==================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not name or not email or not password:

            flash(
                "Please complete all fields.",
                "danger"
            )

        elif len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "danger"
            )

        else:

            try:

                with get_db() as connection:

                    connection.execute(
                        """
                        INSERT INTO users (
                            name,
                            email,
                            password_hash
                        )
                        VALUES (?, ?, ?)
                        """,
                        (
                            name,
                            email,
                            generate_password_hash(password)
                        )
                    )

                flash(
                    "Account created successfully.",
                    "success"
                )

                return redirect(url_for("login"))

            except sqlite3.IntegrityError:

                flash(
                    "This email is already registered.",
                    "danger"
                )

    return render_template("register.html")


# ==================================================
# LOGIN
# ==================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        with get_db() as connection:

            user = connection.execute(
                """
                SELECT *
                FROM users
                WHERE email = ?
                """,
                (email,)
            ).fetchone()

        if user and check_password_hash(
            user["password_hash"],
            password
        ):

            session.clear()

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template("login.html")


# ==================================================
# LOGOUT
# ==================================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    flash(
        "You have been logged out.",
        "success"
    )

    return redirect(url_for("home"))


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/dashboard")
@login_required
def dashboard():

    user_id = session["user_id"]

    with get_db() as connection:

        user = connection.execute(
            """
            SELECT name, email
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

        rows = connection.execute(
            """
            SELECT
                id,
                original_filename,
                status,
                created_at,
                result_json,
                ai_report_json

            FROM reports

            WHERE user_id = ?

            ORDER BY id DESC

            LIMIT 5
            """,
            (user_id,)
        ).fetchall()

        total_uploads = connection.execute(
            """
            SELECT COUNT(*)
            FROM reports
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()[0]

    reports = [
        dict(row) | {
            "filename": row["original_filename"]
        }
        for row in rows
    ]

    latest_result = None
    latest_report_id = None
    latest_ai_report = None

    for row in rows:

        if row["result_json"]:

            try:

                latest_result = json.loads(
                    row["result_json"]
                )

                latest_report_id = row["id"]

                if row["ai_report_json"]:

                    try:

                        latest_ai_report = json.loads(
                            row["ai_report_json"]
                        )

                    except (TypeError, json.JSONDecodeError):

                        latest_ai_report = None

                break

            except (TypeError, json.JSONDecodeError):

                continue

    return render_template(
        "dashboard.html",
        user=user,
        reports=reports,
        total_uploads=total_uploads,
        latest_result=latest_result,
        latest_report_id=latest_report_id,
        latest_ai_report=latest_ai_report
    )


# ==================================================
# ENVIRONMENT PAGE
# ==================================================

@app.route("/environment")
@login_required
def environment():

    return render_template("environment.html")


# ==================================================
# CSV UPLOAD
# ==================================================

@app.route("/upload", methods=["POST"])
@login_required
def upload():

    uploaded = (
        request.files.get("dataset")
        or request.files.get("file")
    )

    if not uploaded or not uploaded.filename:

        flash(
            "Please select a CSV file.",
            "danger"
        )

        return redirect(url_for("dashboard"))

    if not allowed_file(uploaded.filename):

        flash(
            "Only CSV files are allowed.",
            "danger"
        )

        return redirect(url_for("dashboard"))

    original_filename = (
        secure_filename(uploaded.filename)
        or "dataset.csv"
    )

    user_id = session["user_id"]

    user_folder = (
        Path(app.config["UPLOAD_FOLDER"])
        / str(user_id)
    )

    user_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    stored_filename = str(uuid.uuid4()) + ".csv"

    save_path = user_folder / stored_filename

    report_id = None

    try:

        uploaded.save(save_path)

        with get_db() as connection:

            cursor = connection.execute(
                """
                INSERT INTO reports (
                    user_id,
                    original_filename,
                    stored_filename,
                    status
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    user_id,
                    original_filename,
                    stored_filename,
                    "Processing"
                )
            )

            report_id = cursor.lastrowid

        # 1. Random Forest or dynamic statistical analysis

        result = analyze_csv(
            save_path,
            user_id,
            report_id
        )

        # 2. Read the original uploaded CSV

        uploaded_frame = pd.read_csv(save_path)

        # 3. Recalculate dynamic statistics across all
        # eligible numeric parameters, not only ML features.

        dynamic_result = build_dynamic_only_result(
            uploaded_frame,
            ""
        )

        result["parameter_statistics"] = (
            dynamic_result["parameter_statistics"]
        )

        result["missing_values"] = (
            dynamic_result["missing_values"]
        )

        result["outlier_counts"] = (
            dynamic_result["outlier_counts"]
        )

        result["numeric_parameters"] = (
            dynamic_result["numeric_parameters"]
        )

        result["total_missing"] = (
            dynamic_result["total_missing"]
        )

        result["total_columns"] = (
            dynamic_result["total_columns"]
        )

        # 4. Generate chart data from actual CSV values.

        result["chart_data"] = build_chart_data(
            uploaded_frame,
            result["parameter_statistics"],
            result
        )

        # 5. Scientific health assessment

        health_assessment = build_health_assessment(
            uploaded_frame
        )

        result["health_assessment"] = health_assessment

        # 6. AI interpretation

        ai_error = None

        try:

            ai_report = generate_ai_report(
                result,
                health_assessment
            )

            if not isinstance(ai_report, dict):

                raise RuntimeError(
                    "AI interpreter returned an invalid response."
                )

            if ai_report.get("status") != "success":

                ai_error = ai_report.get(
                    "error",
                    "AI research could not be completed."
                )

        except Exception as error:

            app.logger.exception(
                "OpenAI interpretation failed"
            )

            ai_error = str(error)

            ai_report = {

                "status": "unavailable",

                "research_performed": False,

                "model": None,

                "report_markdown": (
                    "## AI Research Temporarily Unavailable\n\n"
                    "The statistical and scientific analysis was saved, "
                    "but AI web research could not be completed. "
                    "Check the API configuration and try again."
                ),

                "citations": [],

                "sources": [],

                "source_count": 0,

                "generated_at": None,

                "error": ai_error

            }

        # 7. Save all results

        with get_db() as connection:

            connection.execute(
                """
                UPDATE reports

                SET status = ?,
                    result_json = ?,
                    ai_report_json = ?

                WHERE id = ?
                AND user_id = ?
                """,
                (
                    "Analysis completed",
                    json.dumps(result, allow_nan=False),
                    json.dumps(ai_report),
                    report_id,
                    user_id
                )
            )

        if ai_error:

            flash(
                "Statistical and scientific analysis completed, "
                "but the AI research report could not be generated. "
                "Check the terminal for details.",
                "warning"
            )

        else:

            flash(
                "Dataset analyzed successfully. "
                "Your AI research report is ready.",
                "success"
            )

    except Exception as error:

        app.logger.exception(
            "Dataset analysis failed"
        )

        if report_id is not None:

            with get_db() as connection:

                connection.execute(
                    """
                    UPDATE reports
                    SET status = ?
                    WHERE id = ?
                    AND user_id = ?
                    """,
                    (
                        "Failed",
                        report_id,
                        user_id
                    )
                )

        flash(
            str(error),
            "danger"
        )

    finally:

        # The uploaded CSV is retained for report history
        # and future processing.

        pass

    return redirect(url_for("dashboard"))
# ==================================================
# ANALYSIS HISTORY
# ==================================================

@app.route("/history")
@login_required
def history():

    with get_db() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                original_filename,
                status,
                created_at

            FROM reports

            WHERE user_id = ?

            ORDER BY id DESC
            """,
            (session["user_id"],)
        ).fetchall()

    reports = [
        dict(row) | {
            "filename": row["original_filename"]
        }
        for row in rows
    ]

    return render_template(
        "history.html",
        reports=reports
    )


# ==================================================
# INDIVIDUAL REPORT
# ==================================================

@app.route("/report/<int:report_id>")
@login_required
def report(report_id):

    with get_db() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM reports

            WHERE id = ?
            AND user_id = ?
            """,
            (
                report_id,
                session["user_id"]
            )
        ).fetchone()

    if row is None:
        abort(404)

    if not row["result_json"]:

        flash(
            "This upload does not have a completed report.",
            "warning"
        )

        return redirect(url_for("history"))

    report_data = dict(row)

    report_data["filename"] = row["original_filename"]

    result = json.loads(row["result_json"])

    ai_report = None

    if row["ai_report_json"]:

        try:

            ai_report = json.loads(
                row["ai_report_json"]
            )

        except (TypeError, json.JSONDecodeError):

            ai_report = None

    return render_template(
        "report.html",
        report=report_data,
        result=result,
        ai_report=ai_report
    )


# ==================================================
# FILE SIZE ERROR
# ==================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "File is too large. Maximum allowed size is 20 MB.",
        "danger"
    )

    return redirect(url_for("dashboard"))


# ==================================================
# APPLICATION START
# ==================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )