import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# interpolation >< extrapolation
def create_recusive_data (data , windown_size) :
    i = 1
    while i < windown_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i)
        i+= 1
    data["target"] = data["co2"].shift(-i)

    return data.dropna(axis=0)

data = pd.read_csv("./datasets/Time-series-datasets/co2.csv")
# first column: label time

data["time"] = pd.to_datetime(data["time"])
data["co2"] = data["co2"].interpolate()
window_size = 5
date_recusive =create_recusive_data(data,window_size)
# prepare and split data
x = date_recusive.drop(["time" ,"target" ] , axis = 1)
y = date_recusive["target"]
train_size = 0.8
num_sample = len(data)
x_train = x[:int(train_size * num_sample)]
y_train = y[:int(train_size * num_sample)]
x_test = x[int(train_size * num_sample):]
y_test = y[int(train_size * num_sample):]

# use model to train
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)


# infor of the model
print("MAE: {}".format(mean_absolute_error(y_test ,y_pred)))
print("MSE: {}".format(mean_squared_error(y_test,y_pred)))
print("RMSE: {}".format(r2_score(y_test,y_pred)))

# fig , ax = plt.subplots()
# ax.plot(
#     date_recusive["time"][:int(train_size * num_sample)],
#     date_recusive["co2"][:int(train_size * num_sample)] ,
#     label="train") # bộ train
# ax.plot(
#     date_recusive["time"][int(train_size * num_sample):],
#     date_recusive["co2"][int(train_size * num_sample):] ,
#     label="test") # bô test
# ax.plot(
#     date_recusive["time"][int(train_size * num_sample):],
#     y_pred ,
#     label="Prediction") # dự đoán
# ax.set_xlabel("time")
# ax.set_ylabel("co2")
# ax.legend()
# fig.show()
current_data = [380.4 , 490.4 , 423.4 , 379.4 , 400.4]
y_pred_1 = model.predict([current_data])

for i in range(0,10):
    y_pred_2 = model.predict([current_data]).tolist()
    print("predict in week {} is {}".format(i+1 , y_pred_2))
    current_data = current_data[1:] + y_pred_2