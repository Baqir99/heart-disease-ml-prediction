# -*- coding: utf-8 -*-
"""
Created on Fri Apr 17 16:09:13 2026

@author: bakir
"""

# ============================================================
# Heart Disease Prediction using Structured Medical Dataset
# Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
# Optional: XGBoost
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION SECTION
# ============================================================

CONFIG = {
    # Path to your CSV file
    "csv_path": r"D:\projects\Machine Learning Tasks CodeAlpha M1\Disease prediction form medical data\heart_disease_uci.csv",

    # Output root directory
    "output_dir": r"D:\projects\Machine Learning Tasks CodeAlpha M1\Disease prediction form medical data\results",

    # Target column
    "target_column": "num",

    # Classification mode:
    # "auto"   -> if more than 2 classes, keep multiclass
    # "binary" -> convert num > 0 to 1, num == 0 to 0
    # "multi"  -> keep original multiclass labels
    "task_mode": "auto",

    # Test split
    "test_size": 0.2,
    "random_state": 42,

    # Optional: try XGBoost if installed
    "use_xgboost": True,

    # Save plots dpi
    "plot_dpi": 300
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def create_directories(base_dir, model_names):
    os.makedirs(base_dir, exist_ok=True)
    os.makedirs(os.path.join(base_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "reports"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "confusion_matrices"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "comparison"), exist_ok=True)

    for model_name in model_names:
        os.makedirs(os.path.join(base_dir, "models", model_name), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "reports", model_name), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "predictions", model_name), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "confusion_matrices", model_name), exist_ok=True)


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    print(f"[INFO] Dataset loaded successfully: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    return df


def prepare_target(df, target_column, task_mode="auto"):
    df = df.copy()

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    # Replace common missing markers if present
    df = df.replace("?", np.nan)

    # Convert target to numeric if needed
    df[target_column] = pd.to_numeric(df[target_column], errors="coerce")

    # Drop rows where target is missing
    before_rows = len(df)
    df = df.dropna(subset=[target_column]).copy()
    after_rows = len(df)

    if before_rows != after_rows:
        print(f"[INFO] Dropped {before_rows - after_rows} rows due to missing target.")

    unique_classes = sorted(df[target_column].unique())
    print(f"[INFO] Original target classes: {unique_classes}")

    if task_mode == "binary":
        df[target_column] = df[target_column].apply(lambda x: 0 if x == 0 else 1)
        print("[INFO] Converted target to binary classification: 0 vs disease(1)")
        final_mode = "binary"

    elif task_mode == "multi":
        print("[INFO] Keeping original multi-class target.")
        final_mode = "multi"

    elif task_mode == "auto":
        if len(unique_classes) > 2:
            print("[INFO] Auto mode selected: keeping multi-class target.")
            final_mode = "multi"
        else:
            print("[INFO] Auto mode selected: dataset already binary.")
            final_mode = "binary"

    else:
        raise ValueError("task_mode must be one of: 'auto', 'binary', 'multi'")

    return df, final_mode


def infer_feature_types(df, target_column):
    # Known categorical columns
    known_categorical = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal', 'dataset']

    feature_columns = [col for col in df.columns if col != target_column]

    # Detect categorical (including object type automatically)
    categorical_features = [
        col for col in feature_columns
        if col in known_categorical or df[col].dtype == 'object'
    ]

    numerical_features = [
        col for col in feature_columns
        if col not in categorical_features
    ]

    print(f"[INFO] Categorical features: {categorical_features}")
    print(f"[INFO] Numerical features: {numerical_features}")

    return numerical_features, categorical_features


def build_preprocessor(numerical_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def get_models(use_xgboost=True, task_type="multi"):
    models = {
        "Logistic_Regression": LogisticRegression(
            max_iter=5000,
            random_state=42,
            class_weight="balanced"
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
            class_weight="balanced"
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced"
        )
    }

    if use_xgboost:
        try:
            from xgboost import XGBClassifier

            if task_type == "binary":
                xgb_model = XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42
                )
            else:
                xgb_model = XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=42
                )

            models["XGBoost"] = xgb_model
            print("[INFO] XGBoost is available and added.")
        except ImportError:
            print("[INFO] XGBoost not installed. Skipping XGBoost.")

    return models


def calculate_metrics(y_true, y_pred, average_type="weighted"):
    metrics_dict = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average_type, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average_type, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=average_type, zero_division=0)
    }
    return metrics_dict


def save_classification_report(y_true, y_pred, labels, output_csv_path):
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(output_csv_path, index=True)
    return report_df


def save_confusion_matrix(y_true, y_pred, labels, class_names, output_img_path, title, dpi=300):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_img_path, dpi=dpi)
    plt.close()

    return cm


def save_predictions(X_test, y_test, y_pred, output_csv_path):
    pred_df = X_test.copy()
    pred_df["Actual"] = y_test
    pred_df["Predicted"] = y_pred
    pred_df.to_csv(output_csv_path, index=False)


def train_evaluate_and_save(
    model_name,
    model,
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test,
    base_output_dir,
    average_type,
    class_labels,
    class_names,
    plot_dpi=300
):
    print(f"\n[INFO] Training model: {model_name}")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics_dict = calculate_metrics(y_test, y_pred, average_type=average_type)

    print(f"[RESULT] {model_name}")
    print(f"Accuracy : {metrics_dict['accuracy']:.4f}")
    print(f"Precision: {metrics_dict['precision']:.4f}")
    print(f"Recall   : {metrics_dict['recall']:.4f}")
    print(f"F1-score : {metrics_dict['f1_score']:.4f}")

    # ---------------------------
    # Save model
    # ---------------------------
    model_save_path = os.path.join(base_output_dir, "models", model_name, f"{model_name}.joblib")
    joblib.dump(pipeline, model_save_path)

    # ---------------------------
    # Save classification report
    # ---------------------------
    report_csv_path = os.path.join(
        base_output_dir, "reports", model_name, f"{model_name}_classification_report.csv"
    )
    report_df = save_classification_report(y_test, y_pred, class_labels, report_csv_path)

    # ---------------------------
    # Save confusion matrix
    # ---------------------------
    cm_img_path = os.path.join(
        base_output_dir, "confusion_matrices", model_name, f"{model_name}_confusion_matrix.png"
    )
    cm = save_confusion_matrix(
        y_test,
        y_pred,
        labels=class_labels,
        class_names=class_names,
        output_img_path=cm_img_path,
        title=f"{model_name} - Confusion Matrix",
        dpi=plot_dpi
    )

    # Also save confusion matrix values as CSV
    cm_csv_path = os.path.join(
        base_output_dir, "confusion_matrices", model_name, f"{model_name}_confusion_matrix.csv"
    )
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(cm_csv_path)

    # ---------------------------
    # Save predictions
    # ---------------------------
    pred_csv_path = os.path.join(
        base_output_dir, "predictions", model_name, f"{model_name}_predictions.csv"
    )
    save_predictions(X_test, y_test, y_pred, pred_csv_path)

    return {
        "model_name": model_name,
        "accuracy": metrics_dict["accuracy"],
        "precision": metrics_dict["precision"],
        "recall": metrics_dict["recall"],
        "f1_score": metrics_dict["f1_score"]
    }


# ============================================================
# 3. MAIN PROGRAM
# ============================================================

def main():
    # ---------------------------
    # Load dataset
    # ---------------------------
    df = load_data(CONFIG["csv_path"])

    # Replace common missing value marker
    df = df.replace("?", np.nan)

    # Try converting all columns that should be numeric
    for col in df.columns:
        if col != CONFIG["target_column"]:
            df[col] = pd.to_numeric(df[col], errors="ignore")

    # ---------------------------
    # Prepare target
    # ---------------------------
    df, final_mode = prepare_target(
        df=df,
        target_column=CONFIG["target_column"],
        task_mode=CONFIG["task_mode"]
    )

    target_column = CONFIG["target_column"]

    # ---------------------------
    # Infer feature types
    # ---------------------------
    numerical_features, categorical_features = infer_feature_types(df, target_column)

    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    # ---------------------------
    # Encode target if needed
    # ---------------------------
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    class_labels = list(range(len(label_encoder.classes_)))
    class_names = [str(c) for c in label_encoder.classes_]

    print(f"[INFO] Final class names: {class_names}")

    # ---------------------------
    # Train-test split
    # ---------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=y_encoded
    )

    print(f"[INFO] X_train shape: {X_train.shape}")
    print(f"[INFO] X_test shape : {X_test.shape}")

    # ---------------------------
    # Preprocessor
    # ---------------------------
    preprocessor = build_preprocessor(numerical_features, categorical_features)

    # ---------------------------
    # Models
    # ---------------------------
    task_type_for_models = "binary" if len(np.unique(y_encoded)) == 2 else "multi"
    models = get_models(
        use_xgboost=CONFIG["use_xgboost"],
        task_type=task_type_for_models
    )

    create_directories(CONFIG["output_dir"], list(models.keys()))

    # Save label mapping
    label_map_df = pd.DataFrame({
        "Encoded_Label": class_labels,
        "Original_Label": class_names
    })
    label_map_df.to_csv(
        os.path.join(CONFIG["output_dir"], "comparison", "label_mapping.csv"),
        index=False
    )

    # ---------------------------
    # Evaluation averaging
    # ---------------------------
    average_type = "binary" if len(np.unique(y_encoded)) == 2 else "weighted"

    # ---------------------------
    # Train and evaluate each model
    # ---------------------------
    all_results = []

    for model_name, model in models.items():
        result = train_evaluate_and_save(
            model_name=model_name,
            model=model,
            preprocessor=preprocessor,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            base_output_dir=CONFIG["output_dir"],
            average_type=average_type,
            class_labels=class_labels,
            class_names=class_names,
            plot_dpi=CONFIG["plot_dpi"]
        )
        all_results.append(result)

    # ---------------------------
    # Save comparison results
    # ---------------------------
    comparison_df = pd.DataFrame(all_results)
    comparison_df = comparison_df.sort_values(by="f1_score", ascending=False)

    comparison_csv_path = os.path.join(
        CONFIG["output_dir"], "comparison", "model_comparison.csv"
    )
    comparison_df.to_csv(comparison_csv_path, index=False)

    print("\n[INFO] Model comparison saved.")
    print(comparison_df)

    # ---------------------------
    # Save best model info
    # ---------------------------
    best_model_row = comparison_df.iloc[0]
    best_model_info_path = os.path.join(
        CONFIG["output_dir"], "comparison", "best_model.txt"
    )
    with open(best_model_info_path, "w") as f:
        f.write("Best Model Information\n")
        f.write("======================\n")
        for col in comparison_df.columns:
            f.write(f"{col}: {best_model_row[col]}\n")

    print(f"\n[INFO] Best model: {best_model_row['model_name']}")
    print(f"[INFO] All outputs saved to: {CONFIG['output_dir']}")


# ============================================================
# 4. RUN
# ============================================================

if __name__ == "__main__":
    main()