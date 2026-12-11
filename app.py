import flask
from flask import Flask, request, render_template
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier

with open("Model.pkl", "rb") as file:
    model = pickle.load(file)
app=Flask(__name__)
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/predict",methods=["GET","POST"])
def predict():
    values=[float(i) for i in request.form.values()]
    result= model.predict([values])
    return render_template("index.html", prediction=float(result[0]))


if __name__ == "__main__":
    app.run(debug=True)