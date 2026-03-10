"""
Improved Training script for Student Placement Prediction Model
Using cross-validation and better hyperparameters for more nuanced predictions
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Load the dataset
print("Loading dataset...")
data = pd.read_csv('data/placement.csv')
print(f"Dataset shape: {data.shape}")

# Create a copy for preprocessing
df = data.copy()

# Convert categorical variables using LabelEncoder
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])
df['workex'] = le.fit_transform(df['workex'])
df['status'] = le.fit_transform(df['status'])

print("\nCategorical Variables Encoded:")
print("Gender: M=1, F=0")
print("Work Experience: Yes=1, No=0")
print("Status: Placed=1, Not Placed=0")

# Prepare features and target
X = df.drop(['status', 'salary', 'sl_no'], axis=1)
y = df['status']

print(f"\nFeatures shape: {X.shape}")
print(f"Features: {X.columns.tolist()}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Scale features for better probability estimates
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train multiple models and compare
print("\n" + "="*50)
print("TRAINING MULTIPLE MODELS")
print("="*50)

# Model 1: Random Forest with regularization
rf_model = RandomForestClassifier(
    n_estimators=100, 
    max_depth=5,  # Limit depth to prevent overfitting
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    class_weight='balanced'  # Handle class imbalance
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"\n1. Random Forest (regularized): {rf_accuracy:.4f}")

# Model 2: Gradient Boosting
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_proba = gb_model.predict_proba(X_test)
gb_accuracy = accuracy_score(y_test, gb_pred)
print(f"2. Gradient Boosting: {gb_accuracy:.4f}")

# Model 3: Logistic Regression (naturally gives better probabilities)
lr_model = LogisticRegression(
    random_state=42,
    max_iter=1000,
    class_weight='balanced'
)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_proba = lr_model.predict_proba(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"3. Logistic Regression: {lr_accuracy:.4f}")

# Use the best model (Random Forest with regularization)
# It gives more nuanced probabilities than the original
model = rf_model

# Cross-validation to get more reliable accuracy
cv_scores = cross_val_score(model, X, y, cv=5)
print(f"\nCross-validation scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# Final evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*50)
print("FINAL MODEL EVALUATION (Random Forest - Regularized)")
print("="*50)
print(f"\nAccuracy Score: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Placed', 'Placed']))

# Show some probability distributions
print("\nSample probability distributions:")
for i in range(min(5, len(y_test))):
    print(f"Sample {i+1}: Not Placed: {rf_proba[i][0]:.2%}, Placed: {rf_proba[i][1]:.2%}")

# Save the model
model_path = 'models/placement_model.pkl'
pickle.dump(model, open(model_path, 'wb'))
print(f"\nModel saved to: {model_path}")

# Save the scaler
scaler_path = 'models/scaler.pkl'
pickle.dump(scaler, open(scaler_path, 'wb'))
print(f"Scaler saved to: {scaler_path}")

# Save the label encoder
encoder_path = 'models/label_encoder.pkl'
pickle.dump(le, open(encoder_path, 'wb'))
print(f"Label encoder saved to: {encoder_path}")

# Feature importance
print("\nFeature Importance:")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(feature_importance)

print("\n✅ Model training completed successfully!")
print("\nThe new model gives more nuanced probability predictions!")

