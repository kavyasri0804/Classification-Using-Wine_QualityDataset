import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("WineQT.csv")
df = df.drop(['Id'], axis=1)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

k_values = np.arange(3, 50, 2)
test_accuracy_values = []
for i in k_values:
    reg = KNeighborsClassifier(n_neighbors=i)
    reg.fit(X_train, y_train)
    y_test_prediction = reg.predict(X_test)
    test_accuracy_values.append(accuracy_score(y_test, y_test_prediction))
print(f"Best K_value was:{k_values[np.argmax(test_accuracy_values)]}")