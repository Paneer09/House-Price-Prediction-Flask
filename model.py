import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder

import joblib

# Load dataset
df = pd.read_csv("Bengaluru_House_Data.csv")

# Remove unnecessary columns
df.drop(
    ['area_type', 'society', 'availability'],
    axis=1,
    inplace=True
)

# Remove missing rows
df.dropna(inplace=True)

# Convert location names to lowercase
df['location'] = df['location'].str.lower()

# Convert BHK
df['bhk'] = df['size'].apply(
    lambda x: int(x.split(' ')[0])
)

# Convert sqft
def convert_sqft_to_num(x):

    try:

        tokens = x.split('-')

        if len(tokens) == 2:

            return (
                float(tokens[0]) +
                float(tokens[1])
            ) / 2

        return float(x)

    except:

        return np.nan

df['total_sqft'] = df['total_sqft'].apply(
    convert_sqft_to_num
)

# Remove invalid rows
df.dropna(inplace=True)

# Encode location
encoder = LabelEncoder()

df['location'] = encoder.fit_transform(
    df['location']
)


# Features and target
X = df[['location', 'total_sqft', 'bath', 'bhk']]

y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
score = r2_score(y_test, y_pred)

print("R2 Score:", score)

# Save model
joblib.dump(
    model,
    "house_price_model.joblib"
)

# Save encoder
joblib.dump(
    encoder,
    "location_encoder.joblib"
)

print("Model and encoder saved successfully!")