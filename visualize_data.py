import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv('fruit_quality_data.csv')

# 1. Create a Correlation Heatmap (Shows how features relate)
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='YlGnBu')
plt.title('Fruit Feature Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
print("Saved: correlation_heatmap.png")

# 2. Create a Scatter Plot (Ripeness vs Sweetness)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Ripeness_Score', y='Sweetness_Brix', alpha=0.5)
plt.title('Relationship: Ripeness vs Sweetness')
plt.savefig('ripeness_vs_sweetness.png')
print("Saved: ripeness_vs_sweetness.png")

print("\n--- VISUALIZATION COMPLETE ---")
