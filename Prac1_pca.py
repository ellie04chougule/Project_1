# Perform PCA in dimension reduction of numerical data
# a. Pre-process the data through standardization.
# b. Perform PCA to reduce dimension.
# c. Construct the scree plot.
# d. Data visualization in lower dimensional representation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

X = np.array([
    [5,10],
    [3,7],
    [10,15],
    [2,4]
])

print("Original Data Shape:", X.shape)
print("\nOriginal Data:")
print(X)

df = pd.DataFrame(X, columns=[
    'Feature 1', 'Feature 2'
])
print("\nDataFrame Representation:")
print(df)

scaler = StandardScaler()
X_standardized = scaler.fit_transform(X)

print("\nStandardized Data:")
print(X_standardized)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_standardized)

print("\nReduced Data Shape after PCA:", X_pca.shape)
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("Total Variance Retained:",
      np.sum(pca.explained_variance_ratio_))

pca_full = PCA()
pca_full.fit(X_standardized)

plt.figure(figsize=(8,5))
plt.plot(
    range(1, len(pca_full.explained_variance_ratio_) + 1),
    pca_full.explained_variance_ratio_,
    marker='o'
)
plt.xlabel('Principal Components')
plt.ylabel('Explained Variance Ratio')
plt.title('Scree Plot (Numerical Array)')
plt.grid(True)
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1])
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA - 2D Visualization (Numerical Array)')
plt.grid(True)
plt.show()































# # Step 1: Import required libraries
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.datasets import load_iris
# from sklearn.preprocessing import StandardScaler
# from sklearn.decomposition import PCA

# iris = load_iris()
# X = iris.data        # Numerical features
# y = iris.target     # Class labels

# # Convert to DataFrame (optional but useful)
# df = pd.DataFrame(X, columns=iris.feature_names)

# print("Original Data Shape:", df.shape)
# print("\nSample Data:")
# print(df.head())

# scaler = StandardScaler()
# X_standardized = scaler.fit_transform(X)

# print("\nStandardized Data (First 5 rows):")
# print(X_standardized[:5])

# # Reduce dimensions from 4 to 2
# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X_standardized)

# print("\nReduced Data Shape after PCA:", X_pca.shape)
# print("\nExplained Variance Ratio:")
# print(pca.explained_variance_ratio_)
# print("Total Variance Retained:",
#       np.sum(pca.explained_variance_ratio_))

# pca_full = PCA()
# pca_full.fit(X_standardized)

# plt.figure(figsize=(8,5))
# plt.plot(range(1, len(pca_full.explained_variance_ratio_) + 1),
#          pca_full.explained_variance_ratio_,
#          marker='o')
# plt.xlabel('Principal Components')
# plt.ylabel('Explained Variance Ratio')
# plt.title('Scree Plot')
# plt.grid(True)
# plt.show()

# plt.figure(figsize=(8,6))

# for i, target_name in enumerate(iris.target_names):
#     plt.scatter(
#         X_pca[y == i, 0],
#         X_pca[y == i, 1],
#         label=target_name
#     )

# plt.xlabel('Principal Component 1')
# plt.ylabel('Principal Component 2')
# plt.title('PCA - 2D Data Visualization')
# plt.legend()
# plt.grid(True)
# plt.show()

