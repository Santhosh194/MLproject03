import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates age_range and bmi_range categorical features and drops raw age/bmi."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # age_range: 0-30 -> young, 31-60 -> middle-aged, >60 -> old
        age_range = pd.Series(np.nan, index=df.index, dtype="object")
        age_range.loc[(df["age"] > 0) & (df["age"] <= 30)] = "young"
        age_range.loc[(df["age"] > 30) & (df["age"] <= 60)] = "middle-aged"
        age_range.loc[df["age"] > 60] = "old"
        df["age_range"] = age_range

        # bmi_range: <18.5 underweight, 18.5-<25 normal, 25-<30 overweight, >=30 obese
        bmi_range = pd.Series(np.nan, index=df.index, dtype="object")
        bmi_range.loc[df["bmi"] < 18.5] = "underweight"
        bmi_range.loc[(df["bmi"] >= 18.5) & (df["bmi"] < 25.0)] = "normal"
        bmi_range.loc[(df["bmi"] >= 25.0) & (df["bmi"] < 30.0)] = "overweight"
        bmi_range.loc[df["bmi"] >= 30.0] = "obese"
        df["bmi_range"] = bmi_range

        return df.drop(columns=["age", "bmi"])


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """Builds the full preprocessing pipeline saved to artifacts/preprocessor.pkl."""
        try:
            numerical_columns = ["children"]
            categorical_columns = [
                "sex",
                "smoker",
                "region",
                "age_range",
                "bmi_range",
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "one_hot_encoder",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                ]
            )

            logging.info(f"Numerical columns: {numerical_columns}")
            logging.info(f"Categorical columns: {categorical_columns}")

            column_transformer = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns),
                ]
            )

            preprocessor = Pipeline(
                steps=[
                    ("feature_engineer", FeatureEngineer()),
                    ("column_transformer", column_transformer),
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read train and test data completed")
            logging.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

            preprocessing_obj = self.get_data_transformer_object()

            target_column_name = "charges"

            input_feature_train_df = train_df.drop(columns=[target_column_name])
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name])
            target_feature_test_df = test_df[target_column_name]

            logging.info("Applying preprocessing object on training and testing dataframes")

            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )
            input_feature_test_arr = preprocessing_obj.transform(
                input_feature_test_df
            )

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]

            logging.info("Saving preprocessing object")
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj,
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)