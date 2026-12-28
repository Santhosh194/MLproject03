import sys

from flask import Flask, render_template, request
import numpy as np 
import pandas as pd 

from src.exception import CustomException
from src.logger import logging
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

# template_folder matches your existing "templetes" directory name
application = Flask(__name__, template_folder="templetes")
app = application


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    try:
        data = CustomData(
            age=int(request.form.get("age")),
            sex=request.form.get("sex"),
            bmi=float(request.form.get("bmi")),
            children=int(request.form.get("children")),
            smoker=request.form.get("smoker"),
            region=request.form.get("region"),
        )

        pred_df = data.get_data_as_data_frame()
        logging.info(f"Prediction input dataframe:\n{pred_df}")

        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)
        predicted_charge = round(float(results[0]), 2)

        logging.info(f"Predicted insurance charge: {predicted_charge}")

        return render_template("home.html", results=predicted_charge)

    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    app.run(host="localhost", port=5001, debug=True)