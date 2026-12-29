import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)

# Generate dataset
age_years = np.random.randint(1, 13, 1000)
km_driven = np.random.randint(2000, 90001, 1000)
engine_cc = np.random.randint(100, 351, 1000)
owners = np.random.randint(1, 4, 1000)

noise = np.random.normal(0, 4000, 1000)

price_inr = (
    90000
    + 280 * engine_cc
    - 4500 * age_years
    - 0.35 * km_driven
    - 3000 * (owners - 1)
    + noise
)

# Create DataFrame
df = pd.DataFrame({
    "age_years": age_years,
    "km_driven": km_driven,
    "engine_cc": engine_cc,
    "owners": owners,
    "price_inr": price_inr
})

# Features and target
X = df[["age_years", "km_driven", "engine_cc", "owners"]]
y = df["price_inr"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
joblib.dump(model, "two_wheeler_model.pkl")

print("Model saved successfully!")