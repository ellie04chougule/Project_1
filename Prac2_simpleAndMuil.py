# Assignment No. 2 :Implement Simple and Multiple Linear Regression to predict continuous variables.
# https://www.kaggle.com/datasets/yasserh/housing-prices-dataset?

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Prac2_Housing.csv")

print("Dataset Preview:")
print(df.head())

df.fillna(df.select_dtypes(include=np.number).mean(), inplace=True)

y = df["price"]

X_simple = df[["area"]]

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

scaler_s = StandardScaler()

X_train_s = scaler_s.fit_transform(X_train_s)
X_test_s = scaler_s.transform(X_test_s)

model_simple = LinearRegression()

model_simple.fit(X_train_s, y_train_s)

y_pred_s = model_simple.predict(X_test_s)

mse_s = mean_squared_error(y_test_s, y_pred_s)
rmse_s = np.sqrt(mse_s)
r2_s = r2_score(y_test_s, y_pred_s)

print("\nSimple Linear Regression Results")
print("MSE:", mse_s)
print("RMSE:", rmse_s)
print("R2 Score:", r2_s)

X_multi = df.drop("price", axis=1)

X_multi = pd.get_dummies(X_multi, drop_first=True)

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multi, y, test_size=0.2, random_state=42
)

scaler_m = StandardScaler()

X_train_m = scaler_m.fit_transform(X_train_m)
X_test_m = scaler_m.transform(X_test_m)

model_multi = LinearRegression()

model_multi.fit(X_train_m, y_train_m)

y_pred_m = model_multi.predict(X_test_m)

mse_m = mean_squared_error(y_test_m, y_pred_m)
rmse_m = np.sqrt(mse_m)
r2_m = r2_score(y_test_m, y_pred_m)

print("\nMultiple Linear Regression Results")
print("MSE:", mse_m)
print("RMSE:", rmse_m)
print("R2 Score:", r2_m)

print("\nModel Comparison:")

if r2_m > r2_s:
    print("Multiple Linear Regression performs better.")
else:
    print("Simple Linear Regression performs better.")

importance = pd.DataFrame({
    "Feature": X_multi.columns,
    "Coefficient": model_multi.coef_
})

print("\nFeature Importance:")
print(importance.sort_values(by="Coefficient", ascending=False))

plt.figure(figsize=(6,4))

plt.scatter(X_test_s, y_test_s, alpha=0.5)

plt.plot(X_test_s, y_pred_s)

plt.title("Simple Linear Regression")

plt.xlabel("Area (Scaled)")
plt.ylabel("House Price")

plt.show()

plt.figure(figsize=(6,4))

plt.scatter(y_test_m, y_pred_m)

plt.plot(
    [y_test_m.min(), y_test_m.max()],
    [y_test_m.min(), y_test_m.max()]
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Multiple Linear Regression")

plt.show()

print("\nEnter House Details to Predict Price:")

area = float(input("Area: "))
bedrooms = float(input("Bedrooms: "))
bathrooms = float(input("Bathrooms: "))
stories = float(input("Stories: "))

user_data = pd.DataFrame(
    [[area, bedrooms, bathrooms, stories]],
    columns=["area", "bedrooms", "bathrooms", "stories"]
)

temp_data = pd.get_dummies(df.drop("price", axis=1), drop_first=True)

user_data = user_data.reindex(columns=temp_data.columns, fill_value=0)

user_data_scaled = scaler_m.transform(user_data)

prediction = model_multi.predict(user_data_scaled)

print("\nPredicted House Price:", round(prediction[0], 2))


# Enter House Details to Predict Price:
# Area: 5000
# Bedrooms: 3
# Bathrooms: 2
# Stories: 2