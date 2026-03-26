import  pandas as pd
from sklearn.model_selection  import  train_test_split
from sklearn.preprocessing import StandardScaler , MinMaxScaler , OneHotEncoder
from ydata_profiling import ProfileReport
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report , confusion_matrix
from sklearn.feature_selection import SelectKBest, chi2 , f_regression
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
# Task:
#   - Xây dựng 1 classifier vừa dự đoán xem 1 người có bị đột quỵ (stroke) hay không
data = pd.read_csv('datasets/stroke_classification.csv')
# profile = ProfileReport(data)
# profile.to_file('reports/diabetes_report.html')

outcome_target = "smokes"
x = data.drop([outcome_target], axis=1)
y = data[outcome_target]
x_train, x_test, y_train, y_test = train_test_split( x, y, test_size=0.2, random_state=42)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="mean" )),
        ("scaler", MinMaxScaler())
    ]
)
one_hot_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)
processor  = ColumnTransformer(
    [
        ("numeric_transformer" , numeric_transformer, ["bmi"]),
        ("one_hot_transformer" , one_hot_transformer, ["gender"]),
    ]
)
ros = RandomOverSampler(sampling_strategy="not majority" , random_state=42)
cl_model = Pipeline(
    steps=[
        ("preprocessor", processor ),
        ("balance" , ros),
        ("regressor", LogisticRegression()),

    ]
)
cl_model.fit(x_train, y_train)
y_pred = cl_model.predict(x_test)
# for i , j in zip(y_pred, y_test):
#     print("predicted : {} , actual : {}".format(i, j) )
cl_report = classification_report(y_test, y_pred , target_names=["no stroke " , "have stroke"])
print(cl_report)
