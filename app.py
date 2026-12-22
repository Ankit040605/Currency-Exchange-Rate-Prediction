# Currency Exchange Rate Prediction (USD to INR) using synthetic data
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


@st.cache_resource  # train only once, not on every slider move
def train_models():
    data = pd.read_csv("currency_data.csv")
    X = data.drop(columns="exchange_rate")  # inputs
    y = data["exchange_rate"]               # output
    # 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({"Model": name,
                        "R2 score": r2_score(y_test, pred),
                        "MAE (Rs)": mean_absolute_error(y_test, pred)})
    table = pd.DataFrame(results)
    best = table.loc[table["R2 score"].idxmax(), "Model"]  # higher R2 wins
    return models[best], best, table


model, best_name, table = train_models()

st.title("Currency Exchange Rate Prediction")
st.write("Move the sliders and click **Predict rate** to estimate the next USD to INR rate. "
         "Note: the data is synthetic, so do not use this for real trading.")

# One slider for each input: (label, min, max, default)
inputs = {
    "previous_rate": st.slider("Previous rate (Rs per USD)", 75.0, 95.0, 85.0),
    "interest_diff": st.slider("Interest rate difference, India - US (%)", 0.0, 6.0, 3.0),
    "inflation_diff": st.slider("Inflation difference, India - US (%)", -2.0, 6.0, 2.0),
    "oil_price": st.slider("Oil price (USD per barrel)", 50.0, 120.0, 85.0),
    "trade_deficit": st.slider("Trade deficit (billion USD)", 5.0, 35.0, 20.0),
}

if st.button("Predict rate"):
    rate = model.predict(pd.DataFrame([inputs]))[0]
    change = rate - inputs["previous_rate"]
    st.metric("Predicted rate", f"Rs {rate:.2f} per USD",
              f"{change:+.2f}", delta_color="inverse")
    # Position of the rate on a 70 to 100 scale
    st.progress(float(min(max((rate - 70) / 30, 0), 1)), text="Scale: Rs 70 to Rs 100")
    if change > 0.25:
        st.warning("Trend: Rupee weakens")
    elif change < -0.25:
        st.success("Trend: Rupee strengthens")
    else:
        st.info("Trend: Stable")

st.subheader("Model comparison")
st.dataframe(table.round(3), hide_index=True)
st.write(f"Model used for prediction: **{best_name}**")
