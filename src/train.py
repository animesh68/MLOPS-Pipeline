import pandas as pd
import numpy as np
import joblib
import yaml
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import mlflow
import mlflow.sklearn

def main():
    # Robust path resolution for root files (works both from root and src/ directory)
    params_path = "params.yaml"
    if not os.path.exists(params_path):
        params_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "params.yaml")
        
    data_path = "data/processed_Reddit_Data.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed_Reddit_Data.csv")
        
    model_dir = "models"
    if not os.path.exists(model_dir) and not os.path.isabs(model_dir):
        # If running from src, models folder is one level up
        potential_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
        if os.path.exists(potential_models_dir) or os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")):
            model_dir = potential_models_dir

    # Load parameters
    print(f"Loading configurations from {params_path}...")
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    max_features = params["train"]["max_features"]
    test_size = params["train"]["test_size"]
    random_state = params["train"]["random_state"]

    # Ensure models directory exists
    os.makedirs(model_dir, exist_ok=True)

    # Load preprocessed dataset
    print(f"Loading preprocessed dataset from {data_path}...")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Processed dataset not found at {data_path}. Run preprocessing first.")
        
    df = pd.read_csv(data_path)
    df.dropna(inplace=True)

    # Features and Labels
    X = df["comment"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=max_features
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    mlflow.set_experiment("YouTube_Comment_Sentiment_Analysis")

    with mlflow.start_run():
        print("\nTraining Started...\n")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

        print("\nClassification Report:\n")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Log MLflow Params
        mlflow.log_param("model_name", "LogisticRegression")
        mlflow.log_param("max_features", max_features)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)

        # Log MLflow Metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Save model locally
        model_path = os.path.join(model_dir, "sentiment_model.pkl")
        joblib.dump(pipeline, model_path)

        # Log model & artifacts to MLflow
        mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")
        mlflow.log_artifact(model_path)

        print(f"\nModel Saved Successfully to {model_path}!")
        print("MLflow Logging Completed!")

if __name__ == "__main__":
    main()