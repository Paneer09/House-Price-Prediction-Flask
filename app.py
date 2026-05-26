from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("house_price_model.joblib")

# Load saved encoder
encoder = joblib.load("location_encoder.joblib")


locations = encoder.classes_

@app.route('/')
def home():
    return render_template('index.html',locations=locations)

@app.route('/predict', methods=['POST'])
def predict():

    try:

        # Get form data
        location_name = request.form['location'].lower()

        sqft = float(request.form['sqft'])
        bath = int(request.form['bath'])
        bhk = int(request.form['bhk'])

        # Convert text location to encoded number
        location = encoder.transform([location_name])[0]

        # Prepare features
        features = np.array([[location, sqft, bath, bhk]])

        # Predict
        prediction = model.predict(features)

        output = round(prediction[0], 2)

        return render_template(
            'index.html',
            prediction_text=f'Estimated House Price: ₹ {output} Lakhs'
        )

    except:

        return render_template(
            'index.html',
            prediction_text="Invalid Location or Input"
        )

if __name__ == "__main__":
    app.run(debug=True)