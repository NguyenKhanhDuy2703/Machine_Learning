
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def create_recursive_data(data , windown_size) :
    i = 0
    while i < windown_size :
        data["Temperature_{}".format(i+1)] = data["Temperature"].shift(-i)
        data["Demand_{}".format(i+1)] = data["Demand"].shift(-i)
        i+=1
    data["Target"] = data["Demand"].shift(-i)
    return  data.dropna(axis=0)

data = pd.read_csv("./datasets/Time-series-datasets/electricity.csv")
data["Time"] = pd.to_datetime(data["Time"] , utc = True)
data["Date"] = pd.to_datetime(data["Date"])
data["Hour"] = data["Time"].dt.hour
data["Day"] = data["Time"].dt.day
data["Month"] = data["Time"].dt.month
data["Year"] = data["Time"].dt.year

windown_size = 5

data_recursive = create_recursive_data(data , windown_size)
x = data_recursive.drop(["Target" , "Time" , "Date"] , axis = 1)
y = data_recursive["Target"]
sample_split = 0.8

sample_len = len(data_recursive)
x_train = x[:int(sample_split * sample_len)]
y_train = y[:int(sample_split * sample_len)]
x_test = x[int(sample_split * sample_len):]
y_test = y[int(sample_split * sample_len):]

models = LinearRegression()
models.fit(x_train, y_train)
y_pred = models.predict(x_test)

print("MAE {}".format(mean_absolute_error(y_test, y_pred)))
print("R2 {}".format(r2_score(y_test, y_pred)))
print("MSE {}".format(mean_squared_error(y_test, y_pred)))

fig , ax = plt.subplots(figsize=(20,10))
ax.plot(
    data_recursive["Time"][:int(sample_split * sample_len)],
          data_recursive["Demand"][:int(sample_split * sample_len)],
          "b-",
          label="train",

)
ax.plot(
    data_recursive["Time"][int(sample_split * sample_len):],
          data_recursive["Demand"][int(sample_split * sample_len):],
          "b-",
          label="test",
          color="red",
)
ax.plot(
    data_recursive["Time"][int(sample_split * sample_len):],
          y_pred,
          "b-",
          label="pred",
          color="green"
)
ax.legend()
ax.set_xlabel("Time")
ax.set_ylabel("Demand")
plt.xticks(rotation = 45)
plt.tight_layout()
fig.show()