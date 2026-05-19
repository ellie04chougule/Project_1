# Using LSTM for prediction of future weather of cities in Python.
# https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data?

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

df = pd.read_csv("DailyDelhiClimateTest.csv")

data = df['meantemp'].values.reshape(-1,1)

scaler = MinMaxScaler(feature_range=(0,1))
data_scaled = scaler.fit_transform(data)

x = []
y = []

for i in range(30, len(data_scaled)):
    x.append(data_scaled[i-30:i, 0])
    y.append(data_scaled[i, 0])

x, y = np.array(x), np.array(y)
x = np.reshape(x, (x.shape[0], x.shape[1], 1))

split = int(0.8 * len(x))
x_train, x_test = x[:split], x[split:]
y_train, y_test = y[:split], y[split:]

model = Sequential()

model.add(LSTM(50, return_sequences=True, input_shape=(x.shape[1],1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

model.fit(x_train, y_train, epochs=10, batch_size=32)

predicted = model.predict(x_test)
predicted = scaler.inverse_transform(predicted.reshape(-1,1))
y_test_actual = scaler.inverse_transform(y_test.reshape(-1,1))

plt.plot(y_test_actual, label="Actual")
plt.plot(predicted, label="Predicted")
plt.legend()
plt.show()
