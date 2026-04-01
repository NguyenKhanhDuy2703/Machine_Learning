import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# interpolation >< extrapolation
def create_recusive_data (data , windown_size , target_size) :
    i = 1
    while i < windown_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i)
        i+= 1
    i = 0
    while i < target_size:
       data["target_{}".format(i)] = data["co2"].shift(-i-windown_size)
       i+=1

    return data.dropna(axis=0)

data = pd.read_csv("./datasets/Time-series-datasets/co2.csv")
# first column: label time


data["time"] = pd.to_datetime(data["time"])
data["co2"] = data["co2"].interpolate()
window_size = 5
target_size = 3

data_direct =create_recusive_data(data,window_size , target_size)
# prepare and split data
targets = ["target_{}".format(i) for i in range(target_size)]
x = data_direct.drop(["time"] + targets, axis=1)
y = data_direct[targets]

models =[LinearRegression() for _ in range(target_size)]

train_size = 0.8
num_sample = len(data)

x_train = x[:int(train_size * num_sample)]
y_train = y[:int(train_size * num_sample)]
x_test = x[int(train_size * num_sample):]
y_test = y[int(train_size * num_sample):]

r2 =[]
mae = []
mse =[]
for index , model in enumerate(models) :
    model.fit(x_train, y_train["target_{}".format(index)])
    y_pred = model.predict(x_test)
    mae.append(mean_absolute_error(y_test["target_{}".format(index)], y_pred))
    r2.append(r2_score(y_test["target_{}".format(index)], y_pred))
    mse.append(mean_squared_error(y_test["target_{}".format(index)], y_pred))

print("R2 score :{}".format(r2))
print("MAE score :{}".format(mae))
print("MSE score :{}".format(mse))