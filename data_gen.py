import pandas as pd
import numpy as np

# This makes our "random" data predictable so we can study it
np.random.seed(42)
n_fruits = 1500

# External features we can observe without cutting the fruit
data = {
    'Size_cm': np.random.uniform(5, 15, n_fruits),
    'Weight_g': np.random.uniform(100, 500, n_fruits),
    'Ripeness_Score': np.random.uniform(1, 10, n_fruits),
    'Juiciness_Score': np.random.uniform(1, 10, n_fruits),
    'Roundness_Score': np.random.uniform(0.5, 1.0, n_fruits)
}

df = pd.DataFrame(data)

# Internal attributes (The targets our AI will try to predict)
# We create a mathematical relationship so the AI has something to 'learn'
df['Sweetness_Brix'] = (df['Ripeness_Score'] * 1.5) + (df['Juiciness_Score'] * 0.2) + np.random.normal(0, 0.5, n_fruits)
df['Vitamin_C_mg'] = (df['Size_cm'] * 0.8) + (df['Ripeness_Score'] * 2.0) + np.random.normal(0, 1.2, n_fruits)

# Save the data to a file
df.to_csv('fruit_quality_data.csv', index=False)
print("--- SUCCESS ---")
print("File 'fruit_quality_data.csv' has been created.")
