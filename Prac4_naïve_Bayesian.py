
# https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification?

import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

train_df = pd.read_csv('train.csv')

X = train_df.drop('price_range', axis=1)
y = train_df['price_range']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

clf = GaussianNB()
clf.fit(X_train, y_train)

y_val_pred = clf.predict(X_val)
val_accuracy = accuracy_score(y_val, y_val_pred)


print(f"Validation Accuracy: {val_accuracy:.4f}")


test_df = pd.read_csv('test.csv')
if 'id' in test_df.columns:
	X_test = test_df.drop('id', axis=1)
else:
	X_test = test_df

test_pred = clf.predict(X_test)

print("Test Set Predictions (first 20):")
print(f"{'Index':<6} | {'Predicted Price Range':<20}")
print("-" * 32)
for idx, pred in enumerate(test_pred[:20], 1):
	print(f"{idx:<6} | {pred:<20}")
	
print("\nPrice Range Labels:")
print("0 → Low Cost Mobile")
print("1 → Medium Cost Mobile")
print("2 → High Cost Mobile")
print("3 → Very High Cost Mobile")