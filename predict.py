import pickle
import pandas as pd

# 1. Load the saved pipeline (includes OneHotEncoder + LinearRegression)
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# 2. Load new house data pushed to GitHub
new_data = pd.read_csv('/app/data/new_houses.csv')

# 3. Predict directly (OneHotEncoder runs automatically)
new_data['predicted_price'] = model.predict(new_data).round(2)

# 4. Print results to console
print("\n=== HOUSE PRICE PREDICTION RESULTS ===")
print(new_data.to_string(index=False))
