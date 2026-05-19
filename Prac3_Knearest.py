# 3. Write a program to implement k-Nearest Neighbour algorithm to classify the iris data set. Print
# both correct and wrong predictions. Python ML library classes can be used for this problem.

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Correct and Wrong Predictions:\n")

for i in range(len(y_test)):

    actual = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_pred[i]]

    if y_test[i] == y_pred[i]:
        print(f"Correct Prediction -> Actual: {actual}, Predicted: {predicted}")
    else:
        print(f"Wrong Prediction -> Actual: {actual}, Predicted: {predicted}")

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)




# https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification?
# The code predicts the price range category of a mobile phone based on its features using the k-Nearest Neighbour (k-NN) algorithm.

# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import accuracy_score

# data = pd.read_csv("train.csv")   

# X = data.drop("price_range", axis=1)
# y = data["price_range"]

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(X_train, y_train)

# y_pred = knn.predict(X_test)

# print("\nPredictions vs Actual (Only 20 entries):")
# for actual, pred in list(zip(y_test, y_pred))[:20]:
#     if actual == pred:
#         print(f"Correct Prediction: Actual={actual}, Predicted={pred}")
#     else:
#         print(f"Wrong Prediction: Actual={actual}, Predicted={pred}")

# print("\nAccuracy:", accuracy_score(y_test, y_pred))
