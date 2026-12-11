
#  Wine Quality Prediction Using K-Nearest Neighbors (KNN) Classification

##  Project Overview

Wine Quality Prediction is a Machine Learning project that predicts the quality of wine based on different physicochemical properties.

This project uses **K-Nearest Neighbors (KNN) Classification**, a supervised Machine Learning algorithm, to classify wine quality using features such as fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, sulfur dioxide, density, pH, sulphates, and alcohol.

The model is developed using Python and Scikit-learn and integrated with a web application using Flask, HTML, and CSS.

##  Project Objectives

- Predict wine quality based on physicochemical properties.
- Load and process the Wine Quality dataset.
- Perform data preprocessing.
- Identify independent and dependent variables.
- Split the dataset into training and testing data.
- Train a KNN classification model.
- Evaluate model performance using classification metrics.
- Save the trained model using Pickle.
- Integrate the trained model with a Flask web application.

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization library |
| Scikit-learn | Machine Learning |
| K-Nearest Neighbors | Classification algorithm |
| Pickle | Saving and loading the trained model |
| Flask | Web application development |
| HTML | Frontend structure |
| CSS | Frontend styling |

##  Project Structure

```text
Wine-Quality-Prediction/
│
├── WineQT.csv
│
├── main.py
│
├── app.py
│
├── Model.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
└── README.md
```

### File Description

| File | Description |
|---|---|
| `WineQT.csv` | Dataset containing wine physicochemical properties and quality scores |
| `main.py` | Performs data preprocessing, model training, testing, evaluation, and model saving |
| `app.py` | Flask application for predicting wine quality |
| `Model.pkl` | Saved trained KNN classification model |
| `index.html` | Frontend interface for entering wine characteristics |
| `style.css` | Styling for the web application |
| `README.md` | Project documentation |

## 📊 Dataset Description

The project uses a wine quality dataset named `WineQT.csv`.

**Dataset Information:**
- Total Records: 1,143
- Total Columns: 12 after removing the Id column
- Target Variable: `quality`
- Independent Variables: 11
- Dependent Variable: `quality`

### Dataset Features

| Column Name | Description |
|---|---|
| Id | Unique record identifier |
| fixed acidity | Amount of fixed acids |
| volatile acidity | Amount of volatile acids |
| citric acid | Citric acid content |
| residual sugar | Amount of residual sugar |
| chlorides | Chloride content |
| free sulfur dioxide | Free sulfur dioxide content |
| total sulfur dioxide | Total sulfur dioxide content |
| density | Density of wine |
| pH | Acidity or alkalinity level |
| sulphates | Sulphate content |
| alcohol | Alcohol percentage |
| quality | Wine quality score |

##  Independent and Dependent Variables

### 1. Independent Variables (X)

Independent variables are the input features used to predict wine quality.

The project uses the following 11 independent variables:

1. fixed acidity
2. volatile acidity
3. citric acid
4. residual sugar
5. chlorides
6. free sulfur dioxide
7. total sulfur dioxide
8. density
9. pH
10. sulphates
11. alcohol

### 2. Dependent Variable (Y)

The dependent variable is the target value predicted by the Machine Learning model.

- `quality` – Wine quality score.

### Feature Selection in Python

```python
self.df = self.df.drop(['Id'], axis=1)

self.X = self.df.iloc[:, :-1]
self.y = self.df.iloc[:, -1]
```

- `X` represents the independent variables.
- `y` represents the dependent variable (wine quality).

## ⚙️ Project Implementation

### 1. Importing Required Libraries

The following libraries are imported in `main.py`:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import pickle
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings

warnings.filterwarnings("ignore")
```

### 2. Loading the Dataset

The dataset is loaded using Pandas.

```python
self.df = pd.read_csv("WineQT.csv")
```

This loads the wine quality dataset into a Pandas DataFrame.

### 3. Removing Unnecessary Columns

The `Id` column is removed because it is only used as a unique record identifier and is not required for predicting wine quality.

```python
self.df = self.df.drop(['Id'], axis=1)
```

- `axis=1` indicates that a column is being removed.
- The remaining columns are used for model development.

###  4. Selecting Independent and Dependent Variables

The dataset is divided into input features and the target variable.

```python
self.X = self.df.iloc[:, :-1]
self.y = self.df.iloc[:, -1]
```

- Independent variables contain the physicochemical properties of wine.
- Dependent variable contains the wine quality score.

###  5. Splitting Training and Testing Data

The dataset is divided into training and testing datasets using Scikit-learn's `train_test_split()`.

```python
self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
    self.X,
    self.y,
    test_size=0.2,
    random_state=42
)
```

**Dataset splitting:**

- 80% – Training Data
- 20% – Testing Data
- Random State – 42

The training dataset is used to train the model, while the testing dataset is used to evaluate its performance on unseen data.

##  6. Machine Learning Algorithm

### K-Nearest Neighbors (KNN) Classification

K-Nearest Neighbors is a supervised Machine Learning algorithm used for classification and regression problems.

It classifies a new data point based on the majority class of its nearest neighbors.

In this project:

- The KNN classifier is imported from Scikit-learn.
- The number of neighbors (K) is set to 33.
- The model calculates distances between data points.
- It identifies the nearest 33 neighbors.
- It predicts the wine quality based on the majority class among those neighbors.

**Working Process:**

1. Select the value of K.
2. Calculate the distance between the new data point and existing data points.
3. Identify the nearest K neighbors.
4. Consider the quality classes of the nearest neighbors.
5. Assign the majority class as the predicted wine quality.

##  7. Model Training

The KNN classification model is created and trained using the training dataset.

```python
self.reg = KNeighborsClassifier(n_neighbors=33)

self.reg.fit(self.X_train, self.y_train)
```

After training, predictions are generated for the training dataset.

```python
self.train_predictions = self.reg.predict(self.X_train)
```

The model learns the classification patterns from the training data.

### Training Performance Evaluation

```python
print(confusion_matrix(self.y_train, self.train_predictions))

print(accuracy_score(self.y_train, self.train_predictions))

print(classification_report(self.y_train, self.train_predictions))
```

The training performance is evaluated using a confusion matrix, accuracy score, precision, recall, and F1-score.

## 🔍 8. Model Testing

The trained model is tested using the testing dataset.

```python
self.test_predictions = self.reg.predict(self.X_test)
```

This generates predicted wine quality scores for the testing data.

### Testing Performance Evaluation

```python
print(confusion_matrix(self.y_test, self.test_predictions))

print(accuracy_score(self.y_test, self.test_predictions))

print(classification_report(self.y_test, self.test_predictions))
```

The testing performance helps to understand how well the trained model predicts wine quality for unseen data.

##  9. Model Evaluation

The model performance is evaluated using the following classification metrics:

### A. Confusion Matrix

A confusion matrix is used to compare actual wine quality values with predicted wine quality values.

It displays the correctly and incorrectly classified samples for each quality class.

### B. Accuracy Score

Accuracy measures the proportion of correctly predicted wine quality values out of the total predictions.

**Formula:**

```text
Accuracy = Correct Predictions / Total Predictions
```

### C. Precision

Precision measures how many samples predicted as a particular quality class actually belong to that class.

**Formula:**

```text
Precision = TP / (TP + FP)
```

### D. Recall

Recall measures how many actual samples of a particular quality class are correctly identified by the model.

**Formula:**

```text
Recall = TP / (TP + FN)
```

### E. F1-Score

F1-score is the harmonic mean of precision and recall.

**Formula:**

```text
F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
```

### Evaluation Process

The model is evaluated separately on:

- Training data using `y_train` and `train_predictions`.
- Testing data using `y_test` and `test_predictions`.

## 🧪 10. Custom Input Prediction

The project also predicts wine quality for manually provided input values.

```python
self.reg.predict([[
    6.7, 0.55, 0.38, 3.5, 0.088,
    15, 100, 0.998, 2.8, 0.56, 10.5
]])
```

The input values represent the 11 physicochemical properties of wine.

The model predicts the corresponding wine quality score.

## 11. Saving the Trained Model

After training and evaluation, the trained KNN classification model is saved using Pickle.

```python
with open("Model.pkl", "wb") as f:
    pickle.dump(self.reg, f)
```

The trained model is stored in:

```text
Model.pkl
```

The saved model is loaded again using Pickle to verify that it can generate predictions.

```python
with open("Model.pkl", "rb") as p:
    m = pickle.load(p)
```

This allows the Flask application to use the trained model without training it again every time.

## 12. Flask Web Application

The trained Machine Learning model is integrated with Flask to create a wine quality prediction web application.

### Loading the Saved Model

The saved model is loaded using Pickle in `app.py`.

```python
with open("Model.pkl", "rb") as file:
    model = pickle.load(file)
```

### Creating Flask Application

```python
app = Flask(__name__)
```

### Home Page Route

The home route displays the HTML page.

```python
@app.route("/")
def home():
    return render_template("index.html")
```

### Prediction Route

The prediction route receives wine characteristics from the HTML form.

```python
@app.route("/predict", methods=["GET", "POST"])
def predict():
    values = [float(i) for i in request.form.values()]

    result = model.predict([values])

    return render_template(
        "index.html",
        prediction=float(result[0])
    )
```

**Working Process:**

1. User enters the required wine characteristics.
2. Flask receives the form values.
3. The values are converted into floating-point numbers.
4. The input values are passed to the saved KNN model.
5. The model predicts the wine quality.
6. The predicted quality score is passed back to the HTML page.

##  Complete Project Workflow

```text
               Dataset (WineQT.csv)
                       |
                       ↓
                Data Preprocessing
                       |
                       ↓
                 Remove Id Column
                       |
                       ↓
          Independent and Dependent Data
                       |
                       ↓
                Train-Test Split
                       |
                       ↓
             KNN Classification Model
                       |
                       ↓
                 Model Training
                       |
                       ↓
                  Model Testing
                       |
                       ↓
                Model Evaluation
                       |
                       ↓
                 Custom Prediction
                       |
                       ↓
                 Save Model.pkl
                       |
                       ↓
              Flask Web Application
                       |
                       ↓
               User Enters Details
                       |
                       ↓
              Wine Quality Prediction
                       |
                       ↓
             Display Predicted Quality
```

##  How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Wine-Quality-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib scikit-learn flask
```

### Step 4: Train the Machine Learning Model

Run the following command:

```bash
python main.py
```

This performs:

- Dataset loading
- Data preprocessing
- Removing the unnecessary Id column
- Independent and dependent variable selection
- Training and testing data splitting
- KNN model training
- Model testing
- Classification performance evaluation
- Custom input prediction
- Saving the trained model as `Model.pkl`

### Step 5: Run the Flask Application

```bash
python app.py
```

### Step 6: Open the Application

Open the following URL in your browser:

```text
http://127.0.0.1:5000/
```

Enter the wine characteristics and submit the form to get the predicted wine quality.

##  Future Enhancements

- Apply feature scaling to improve KNN performance.
- Find the optimal K value using cross-validation.
- Experiment with other classification algorithms.
- Improve classification performance.
- Add data visualization.
- Improve the web application interface.
- Deploy the application on a cloud platform.

## Learning Outcomes

Through this project, the following concepts were implemented:

- Python programming
- Object-Oriented Programming
- Pandas and NumPy
- Data preprocessing
- Independent and dependent variable selection
- Training and testing data splitting
- K-Nearest Neighbors Classification
- Model training and testing
- Confusion Matrix
- Accuracy, Precision, Recall, and F1-Score
- Custom input prediction
- Pickle model serialization
- Flask web application development
- Machine Learning model integration
## Deployment Link
 https://classification-using-wine-qualitydataset-i06g.onrender.com

##  Author

**P. Sai Kavya Sri**

Computer Science and Engineering Graduate
