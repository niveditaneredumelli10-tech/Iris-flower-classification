import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.title("🌸 Iris Flower Classification")

data = pd.read_csv("Iris.csv")

X = data.iloc[:, 1:5].values
y = data.iloc[:, 5].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

st.sidebar.header("Enter Flower Measurements")

sl = st.sidebar.number_input("Sepal Length", 0.0)
sw = st.sidebar.number_input("Sepal Width", 0.0)
pl = st.sidebar.number_input("Petal Length", 0.0)
pw = st.sidebar.number_input("Petal Width", 0.0)

if st.button("Predict"):
    prediction = model.predict([[sl, sw, pl, pw]])[0]
    st.success(f"Predicted Species: {prediction}")
