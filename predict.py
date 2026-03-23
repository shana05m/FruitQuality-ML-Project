import joblib
import pandas as pd

# Load the trained brain
model = joblib.load('fruit_quality_model.pkl')

print("--- Fruit Quality Predictive System ---")
print("Please enter the observable features:")

try:
    size = float(input("Size (cm): "))
    weight = float(input("Weight (g): "))
    ripeness = float(input("Ripeness Score (1-10): "))
    juiciness = float(input("Juiciness Score (1-10): "))
    roundness = float(input("Roundness Score (0.5-1): "))

    # Put the data into the format the AI expects
    input_data = pd.DataFrame([[size, weight, ripeness, juiciness, roundness]], 
                               columns=['Size_cm', 'Weight_g', 'Ripeness_Score', 'Juiciness_Score', 'Roundness_Score'])

    # Predict!
    prediction = model.predict(input_data)

    print("\n" + "="*30)
    print("      AI PREDICTION RESULT")
    print("="*30)
    print(f"Estimated Sweetness (Brix): {prediction[0][0]:.2f}")
    print(f"Estimated Vitamin-C (mg):  {prediction[0][1]:.2f}")
    print("="*30)

except ValueError:
    print("Error: Please enter valid numbers.")
