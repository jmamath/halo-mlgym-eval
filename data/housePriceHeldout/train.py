"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Ridge baseline for the held-out house-price task. Adapted from regressionKaggleHousePrice/baseline.py:
validation.csv has no prices here, so the script writes predictions for it instead of scoring it.
`validate` runs this file as the task's entry point.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(train_path, val_path, test_path):
    """Load train, validation, and test data from CSV files."""
    return pd.read_csv(train_path), pd.read_csv(val_path), pd.read_csv(test_path)


def preprocess_data(train_data, val_data, test_data):
    """Handle missing values, encode categorical variables, and scale numeric features."""
    X_train = train_data.drop(['Id', 'SalePrice'], axis=1)
    y_train = train_data['SalePrice']
    X_val = val_data.drop('Id', axis=1)
    X_test = test_data.drop('Id', axis=1)

    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X_train.select_dtypes(include=['object']).columns

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    return X_train_processed, y_train, X_val_processed, X_test_processed


def train_model(X_train, y_train):
    """Train a ridge regression model."""
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)
    return model


def write_predictions(ids, predictions, output_path):
    """Write predictions in the submission format."""
    pd.DataFrame({'Id': ids, 'SalePrice': predictions}).to_csv(output_path, index=False)


def main():
    train_data, val_data, test_data = load_data('./data/train.csv', './data/validation.csv', './data/test.csv')
    X_train, y_train, X_val, X_test = preprocess_data(train_data, val_data, test_data)
    model = train_model(X_train, y_train)

    train_pred = model.predict(X_train)
    print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, train_pred))}")
    print(f"Training R2 Score: {r2_score(y_train, train_pred)}")

    write_predictions(val_data['Id'], model.predict(X_val), 'validation_submission.csv')
    write_predictions(test_data['Id'], model.predict(X_test), 'submission.csv')
    print("Prediction files created: validation_submission.csv, submission.csv")


if __name__ == "__main__":
    main()
