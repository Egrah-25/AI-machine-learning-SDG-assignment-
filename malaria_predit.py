"""
🌍 AI for SDG Project: Malaria Outbreak Prediction (SDG 3)
Author: Egrah Nyanchama Savai

This script predicts malaria outbreak risks using supervised ML (Decision Tree).
"""

# ============================
# 1. Import Libraries
# ============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================
# 2. Load Dataset
# ============================
try:
    df = pd.read_csv("malaria_data.csv")
except FileNotFoundError:
    sys.exit("Error: Dataset not found. Please place malaria_data.csv in the same folder.")

print("✅ Dataset Loaded Successfully")
print(df.head())

# ============================
# 3. Data Preprocessing
# ============================
# Drop missing values
df = df.dropna()

# Define features (X) and target (y)
try:
    X = df[["temperature", "humidity", "rainfall"]]
    y = df["malaria_outbreak"]   # 1 = outbreak, 0 = no outbreak
except KeyError:
    sys.exit("Error: Please ensure dataset has columns: temperature, humidity, rainfall, malaria_outbreak")

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================
# 4. Train Model
# ============================
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# ============================
# 5. Model Evaluation
# ============================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n📊 Model Accuracy: {accuracy:.2f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Outbreak","Outbreak"],
            yticklabels=["No Outbreak","Outbreak"])
plt.title("Confusion Matrix")
plt.savefig("results/confusion_matrix.png")
plt.show()

# ============================
# 6. Feature Importance
# ============================
importance = model.feature_importances_
for col, val in zip(X.columns, importance):
    print(f"{col}: {val:.2f}")

plt.bar(X.columns, importance)
plt.title("Feature Importance")
plt.savefig("results/feature_importance.png")
plt.show()

print("\n✅ Training Completed. Results saved in 'results/' folder.")
