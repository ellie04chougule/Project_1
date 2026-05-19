# Learn Decision trees for regression and classification problem
# a. Split the data set into training and test sets.
# b. Build the decision tree
# c. Check model performances on training and test data sets.
# d. Apply cost complexity pruning to overcome overfitting problem
# e. Apply Random Forest algorithm to overcome overfitting problem.
# f. Apply Ada-boost ensemble method on Decision stumps.
# https://archive.ics.uci.edu/dataset/320/student+performance?

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier


data = pd.read_csv("student-por.csv")
for col in ['G1', 'G2', 'G3']:
    data[col] = pd.to_numeric(data[col], errors='coerce')
data = data.dropna()

for col in data.columns:
    if data[col].dtype == 'object':
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])

data['result'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)
X = data.drop(['G3', 'result'], axis=1)
y = data['result']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_train_pred = dt.predict(X_train)
y_test_pred = dt.predict(X_test)

print("Decision Tree Accuracy:")
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Testing Accuracy :", accuracy_score(y_test, y_test_pred))
dt_pruned = DecisionTreeClassifier(ccp_alpha=0.01, random_state=42)
dt_pruned.fit(X_train, y_train)
y_test_pruned = dt_pruned.predict(X_test)

print("\nPruned Decision Tree Accuracy:")
print("Testing Accuracy:", accuracy_score(y_test, y_test_pruned))
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_test_rf = rf.predict(X_test)

print("\nRandom Forest Accuracy:")
print("Testing Accuracy:", accuracy_score(y_test, y_test_rf))
adb = AdaBoostClassifier(
    n_estimators=50,
    learning_rate=1.0,
    random_state=42,
    algorithm="SAMME"

)

adb.fit(X_train, y_train)
y_test_adb = adb.predict(X_test)
print("\nAdaBoost Accuracy:")
print("Testing Accuracy:", accuracy_score(y_test, y_test_adb))



















# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier, plot_tree
# from sklearn.metrics import accuracy_score
# from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

# iris = load_iris()

# X = iris.data
# y = iris.target

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Decision Tree Model
# dt_model = DecisionTreeClassifier(random_state=42)

# dt_model.fit(X_train, y_train)

# y_train_pred = dt_model.predict(X_train)
# y_test_pred = dt_model.predict(X_test)

# print("Decision Tree Accuracy")

# print("Training Accuracy:",
#       accuracy_score(y_train, y_train_pred))

# print("Testing Accuracy:",
#       accuracy_score(y_test, y_test_pred))

# # Decision Tree Visualization
# plt.figure(figsize=(12,8))

# plot_tree(
#     dt_model,
#     filled=True,
#     feature_names=iris.feature_names,
#     class_names=iris.target_names
# )

# plt.title("Decision Tree")

# plt.show()

# # Cost Complexity Pruning
# path = dt_model.cost_complexity_pruning_path(
#     X_train,
#     y_train
# )

# ccp_alphas = path.ccp_alphas

# pruned_model = DecisionTreeClassifier(
#     ccp_alpha=0.01,
#     random_state=42
# )

# pruned_model.fit(X_train, y_train)

# y_pruned = pruned_model.predict(X_test)

# print("\nPruned Decision Tree Accuracy:",
#       accuracy_score(y_test, y_pruned))

# # Random Forest
# rf_model = RandomForestClassifier(
#     n_estimators=100,
#     random_state=42
# )

# rf_model.fit(X_train, y_train)

# y_rf = rf_model.predict(X_test)

# print("\nRandom Forest Accuracy:",
#       accuracy_score(y_test, y_rf))

# # AdaBoost on Decision Stumps
# ada_model = AdaBoostClassifier(
#     n_estimators=50,
#     random_state=42
# )

# ada_model.fit(X_train, y_train)

# y_ada = ada_model.predict(X_test)

# print("\nAdaBoost Accuracy:",
#       accuracy_score(y_test, y_ada))