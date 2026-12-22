# Currency Exchange Rate Prediction
Predicts the USD to INR rate from 5 inputs using Linear Regression and Random Forest.
The model with the higher R2 score is used. **The data is synthetic (random seed 42), not real market data.**

## Run on Windows
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python -m streamlit run app.py
Run these inside the project folder. Stop the app with Ctrl+C.
