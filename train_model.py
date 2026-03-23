import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# 1. Load the dataset
df = pd.read_csv('fruit_quality_data.csv')

# 2. Define Features (X) and Targets (y)
X = df[['Size_cm', 'Weight_g', 'Ripeness_Score', 'Juiciness_Score', 'Roundness_Score']]
y = df[['Sweetness_Brix', 'Vitamin_C_mg']]

# 3. Split data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Model
print("Training the Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the model
predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

print("\n" + "="*40)
print("       MODEL TRAINING SUMMARY")
print("="*40)
print(f"Accuracy (R2 Score): {r2:.2%}")
print(f"Mean Squared Error:  {mse:.4f}")
print("="*40)

# 6. Save the trained model ('the brain') for the demo
joblib.dump(model, 'fruit_quality_model.pkl')
print("\nSuccess! Model saved as 'fruit_quality_model.pkl'")
