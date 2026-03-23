import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv('fruit_quality_data.csv')
X = df[['Size_cm', 'Weight_g', 'Ripeness_Score', 'Juiciness_Score', 'Roundness_Score']]
y = df['Sweetness_Brix'] # We'll just test one target for comparison

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train two different "Brains"
rf_model = RandomForestRegressor().fit(X_train, y_train)
lr_model = LinearRegression().fit(X_train, y_train)

# Scores
rf_score = r2_score(y_test, rf_model.predict(X_test))
lr_score = r2_score(y_test, lr_model.predict(X_test))

# Create a comparison bar chart
plt.bar(['Random Forest', 'Linear Regression'], [rf_score, lr_score], color=['green', 'blue'])
plt.ylabel('Accuracy (R2 Score)')
plt.title('Model Performance Comparison')
plt.savefig('model_comparison.png')
print(f"Random Forest: {rf_score:.2%}")
print(f"Linear Regression: {lr_score:.2%}")
