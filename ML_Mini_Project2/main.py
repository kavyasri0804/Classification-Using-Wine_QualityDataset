import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import pickle
import sys
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix
import warnings
warnings.filterwarnings("ignore")
class WineQuality:
    def __init__(self):
        try:
            self.df=pd.read_csv("WineQT.csv")
            self.df=self.df.drop(['Id'],axis=1)
            self.X=self.df.iloc[:,:-1]
            self.y=self.df.iloc[:,-1]
            self.X_train,self.X_test,self.y_train,self.y_test=train_test_split(self.X,self.y,test_size=0.2,random_state=42)
            print(self.X_train.shape)
            print(self.y_train.shape)
            print(self.X_test.shape)
            print(self.y_test.shape)
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            print(f"Error line no:{er_line.tb_lineno} due to:{er_msg} reason:{er_type}")
    def training(self):
        try:
            self.reg=KNeighborsClassifier(n_neighbors=33)
            self.reg.fit(self.X_train,self.y_train)
            self.train_predictions=self.reg.predict(self.X_train)
            print(f"Train Performance")
            print(f"Confusion Matrix:\n{confusion_matrix(self.y_train,self.train_predictions)}")
            print(f"{accuracy_score(self.y_train,self.train_predictions)}")
            print(f"{classification_report(self.y_train,self.train_predictions)}")
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            print(f"Error line no:{er_line.tb_lineno} due to:{er_msg} reason:{er_type}")
    def testing(self):
        try:
            self.test_predictions=self.reg.predict(self.X_test)
            print(f"Test Performance")
            print(f"Confusion Matrix:\n{confusion_matrix(self.y_test, self.test_predictions)}")
            print(f"{accuracy_score(self.y_test, self.test_predictions)}")
            print(f"{classification_report(self.y_test, self.test_predictions)}")
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            print(f"Error line no:{er_line.tb_lineno} due to:{er_msg} reason:{er_type}")

    def custom_inputs(self):
        try:
                print(f"Result:{self.reg.predict([[6.7, 0.55, 0.38, 3.5, 0.088, 15, 100, 0.998, 2.8, 0.56, 10.5]])[0]}")
        except Exception as e:
                er_type, er_msg, er_line = sys.exc_info()
                print(f"Error line no:{er_line.tb_lineno} due to:{er_msg} reason:{er_type}")
    def save_the_model(self):
        try:
                with open("Model.pkl", "wb") as f:
                    pickle.dump(self.reg, f)
                with open("Model.pkl", "rb") as p:
                    m = pickle.load(p)
                fixed_acidity = 7.5
                volatile_acidity = 0.69
                citric_acid = 0.55
                residual_sugar = 2.3
                chlorides = 0.071
                free_sulfur_dioxide = 18
                total_sulfur_dioxide = 120
                density = 0.9999
                pH = 3.5
                sulphates = 1.78
                alcohol = 11
                sol = m.predict([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides, free_sulfur_dioxide
                         , total_sulfur_dioxide, density, pH, sulphates, alcohol]])
                print(f"After the loading the model:{float(sol[0])}")
        except Exception as e:
                er_type, er_msg, er_line = sys.exc_info()
                print(f"Error line no:{er_line.tb_lineno} due to:{er_msg} reason:{er_type}")
if __name__ == "__main__":
    try:
            obj = WineQuality()
            obj.training()
            obj.testing()
            obj.save_the_model()
            obj.custom_inputs()
    except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            print(f"Error line no:{er_line.tb_lineno} due to:{er_msg} reason:{er_type}")

