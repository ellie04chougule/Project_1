# Design an object detection model using deep neural networks for simple objects.
# a. Select appropriate dataset and perform data pre-processing
# b. Define architecture in terms of layers
# c. Evaluate Model performance Label the object with appropriate text.

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense

# Load Dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Class Labels
class_names = [
    'Airplane',
    'Automobile',
    'Bird',
    'Cat',
    'Deer',
    'Dog',
    'Frog',
    'Horse',
    'Ship',
    'Truck'
]

print("Training Images Shape:", x_train.shape)
print("Testing Images Shape:", x_test.shape)

# Data Preprocessing
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Display Sample Image
plt.imshow(x_train[0])
plt.title("Sample Image : " + class_names[y_train[0][0]])
plt.axis('off')
plt.show()

# Build CNN Model
model = Sequential()

model.add(Conv2D(
    32,
    (3,3),
    activation='relu',
    input_shape=(32,32,3)
))

model.add(MaxPooling2D((2,2)))

model.add(Conv2D(
    64,
    (3,3),
    activation='relu'
))

model.add(MaxPooling2D((2,2)))

model.add(Conv2D(
    64,
    (3,3),
    activation='relu'
))

model.add(Flatten())

model.add(Dense(
    64,
    activation='relu'
))

model.add(Dense(
    10,
    activation='softmax'
))

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Display Model Summary
model.summary()

# Train Model
history = model.fit(
    x_train,
    y_train,
    epochs=2,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# Evaluate Model
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\nTest Accuracy:", test_accuracy * 100)

# Predict Object
prediction = model.predict(x_test)

predicted_label = np.argmax(prediction[0])

print("\nDetected Object:",
      class_names[predicted_label])

# Display Prediction Result
plt.imshow(x_test[0])

plt.title(
    "Detected Object : " +
    class_names[predicted_label]
)

plt.axis('off')

plt.show()

# Plot Accuracy Graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()

# Save Model
model.save("simple_object_detection_model.h5")

print("\nModel Saved Successfully!")