#Implement a basic RNN for handling sequential data.
# a. Build an RNN for a time-series prediction task.
# b. Train on sequential data (e.g., stock prices).
# c. Evaluate the model using MSE or RMSE for regression tasks.
# d. Visualize predictions vs actual values over time
# https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data?

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Load Dataset
data = pd.read_csv("DailyDelhiClimateTrain.csv")

print(data.head())

# Select Temperature Column
temp = data['meantemp'].values

# Scaling
scaler = MinMaxScaler()

temp_scaled = scaler.fit_transform(
    temp.reshape(-1,1)
)

# Create Sequential Data
X = []
y = []

time_step = 5

for i in range(len(temp_scaled)-time_step):

    X.append(temp_scaled[i:i+time_step])

    y.append(temp_scaled[i+time_step])

X = np.array(X)
y = np.array(y)

# Train Test Split
split = int(len(X)*0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Build RNN Model
model = Sequential()

model.add(
    SimpleRNN(
        50,
        activation='tanh',
        input_shape=(time_step,1)
    )
)

model.add(Dense(1))

# Compile Model
model.compile(
    optimizer='adam',
    loss='mse'
)

# Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_test,y_test)
)

# Predictions
y_pred = model.predict(X_test)

# Inverse Scaling
y_test_actual = scaler.inverse_transform(y_test)
y_pred_actual = scaler.inverse_transform(y_pred)

# Evaluation
mse = mean_squared_error(
    y_test_actual,
    y_pred_actual
)

rmse = np.sqrt(mse)

print("\nMSE:", mse)
print("RMSE:", rmse)

# Visualization
plt.figure(figsize=(10,5))

plt.plot(
    y_test_actual,
    label='Actual Temperature'
)

plt.plot(
    y_pred_actual,
    label='Predicted Temperature'
)

plt.xlabel("Time")
plt.ylabel("Temperature")

plt.title("RNN Time Series Prediction")

plt.legend()

plt.show()