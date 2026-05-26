
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data():
    df = pd.read_csv("data/housing.csv")

    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    X = pd.get_dummies(X)

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )