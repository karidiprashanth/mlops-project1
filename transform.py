import pandas as pd
path = "Iris.csv"
def read_data(path):
    data = pd.read_csv(path)
    data.dropna()
    data.drop_duplicates()
    data.fillna()
    return data
cleaned_data = read_data(path)
print(cleaned_data.describe())
