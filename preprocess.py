import pandas as pd
path = "Iris.csv"
def read_data(path):
    data = pd.read_csv(path)
    data.dropna()
    return data
data1 = read_data(path)
print(data1.describe())

