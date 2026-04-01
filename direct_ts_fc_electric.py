import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def create_direct_data ( data , windown_size , target_size ):
    i = 0
    while i < windown_size:
        data["Temperature_{}".format(i + 1)] = data["Temperature"].shift(i)
        data["Demand_{}".format(i + 1)] = data["Demand"].shift(i)
        i += 1
    i = 0
    while i < target_size:
        data["Target_{}".format(i + 1)] = data["Demand"].shift(i - windown_size)
        i+=1
    return data.dropna(axis = 0 )

data = pd.read_csv("./datasets/Time-series-datasets/electricity.csv")

data["Time"] = pd.to_datetime(data["Time"] , utc = True)
data["Date"] = pd.to_datetime(data["Date"])
data["Hour"] = data["Time"].dt.hour
data["Day"] = data["Time"].dt.day
data["Month"] = data["Time"].dt.month
data["Year"] = data["Time"].dt.year

windown_size = 5
target_size = 3

data_direct = create_direct_data(data , windown_size , target_size)
target_label = ["Target_{}".format(i+1) for i in range(target_size)]
x = data_direct.drop([ "Time" , "Date"]+target_label , axis = 1)
y = data_direct[target_label]
sample_split = 0.8

sample_len = len(data_direct)
x_train = x[:int(sample_split * sample_len)]
y_train = y[:int(sample_split * sample_len)]
x_test = x[int(sample_split * sample_len):]
y_test = y[int(sample_split * sample_len):]

r2 =[]
mae = []
mse =[]

models = [LinearRegression() for _ in range(target_size)]
for index , model in enumerate(models):
    model.fit(x_train , y_train["Target_{}".format(index+1)])
    y_pred = model.predict(x_test)
    mae.append(mean_absolute_error(y_test["Target_{}".format(index+1)], y_pred))
    r2.append(r2_score(y_test["Target_{}".format(index+1)], y_pred))
    mse.append(mean_squared_error(y_test["Target_{}".format(index+1)], y_pred))

print("R2 score :{}".format(r2))
print("MAE score :{}".format(mae))
print("MSE score :{}".format(mse))