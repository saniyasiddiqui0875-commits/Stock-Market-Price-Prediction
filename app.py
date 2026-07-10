import streamlit as st
import joblib 
import pandas as pd
import matplotlib.pyplot as plt

model = joblib.load("stock_model.pkl")

stock = pd.read_csv("data/stock_data.csv")

predictions = pd.read_csv("data/predictions.csv")

stock["Date"] = pd.to_datetime(stock["Date"])

st.set_page_config(
    page_title="Stock Market Price Prediction",
    page_icon="📈",
    layout= "centered"
)

with st.sidebar:
    st.header("📊 Project Information")

    st.write("**Project:** Stock Market Price Prediction")
    st.write("**Model:** Linear Regression")
    st.write("**Dataset:** Yahoo Finance")
    st.write("**Stock:** Apple (AAPL)")
    st.write("**Language:** Python")
    st.write("**Framework:** Streamlit")

    st.markdown("---")

    st.subheader("📈 Model Performance")
    st.write("R² Score : **0.9552**")
    st.write("MAE : **4.19**")
    st.write("RMSE : **5.09**")

    st.markdown("---")

    st.success("Machine Learning Model Loaded Successfully ✅")

st.markdown("""
# 📈 Stock Market Price Prediction
            
Welcome! 👋

This application predicts the **closing price of Apple (AAPL)** stock using a **Machine Learning Linear Regression model**.

Enter the stock details below and click **Predict Closing Price**.
""")

st.markdown("## 📊 Stock Market Visualizations")

chart = st.selectbox(
    "Choose a Visualization",
    (
        "Historical Closing Price",
        "Moving Average Analysis",
        "Trading Volume",
        "Actual vs Predicted"
    )
)

if chart == "Historical Closing Price":

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(stock["Date"], stock["Close"], linewidth=2)

    ax.set_title("Apple Stock Closing Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing Price ($)")

    st.pyplot(fig)

elif chart == "Moving Average Analysis":

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(stock["Date"], stock["Close"], label="Close Price", linewidth=2)

    ax.plot(stock["Date"], stock["MA20"], label="20-Day MA", linewidth=2)

    ax.plot(stock["Date"], stock["MA50"], label="50-Day MA", linewidth=2)

    ax.set_title("Moving Average Analysis")

    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")

    ax.legend()

    st.pyplot(fig)


elif chart == "Trading Volume":

    fig, ax = plt.subplots(figsize=(10,4))

    ax.bar(stock["Date"], stock["Volume"])

    ax.set_title("Trading Volume")

    ax.set_xlabel("Date")

    ax.set_ylabel("Volume")

    st.pyplot(fig)

elif chart == "Actual vs Predicted":

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(predictions["Actual"], label="Actual", linewidth=2)

    ax.plot(predictions["Predicted"], label="Predicted", linewidth=2)

    ax.set_title("Actual vs Predicted Closing Price")

    ax.set_xlabel("Test Samples")

    ax.set_ylabel("Closing Price")

    ax.legend()

    st.pyplot(fig)


st.markdown("### 📋 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Rows", stock.shape[0])
col2.metric("Columns", stock.shape[1])
col3.metric("Features Used", 6)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        open_price = st.number_input("Open Price", value=200.0)
        low_price = st.number_input("Low Price", value=198.0)
        ma20 = st.number_input("20-Day Moving Average", value=199.0)

    with col2:
        high_price = st.number_input("High Price", value=202.0)
        volume = st.number_input("Volume", value=50000000)
        ma50 = st.number_input("50-Day Moving Average", value=195.0)

    submitted = st.form_submit_button("📈 Predict Closing Price")

if submitted:

    input_data = pd.DataFrame(
        [[open_price, high_price, low_price, volume, ma20, ma50]],
        columns=["Open", "High", "Low", "Volume", "MA20", "MA50"]
    )

    prediction = model.predict(input_data)
    
    st.success("Prediction completed successfully!")
    
    st.markdown("---")
    st.subheader("📊 Prediction Result")
    
    st.balloons()

    st.metric(
    label="Predicted Closing Price",
    value=f"${prediction[0]:.2f}"
    )

st.markdown("---")

with st.expander("ℹ️ About this Project"):

    st.write("""
    This application predicts Apple's closing stock price using
    a Linear Regression Machine Learning model trained on
    historical Yahoo Finance data.

    Features Used:
    - Open Price
    - High Price
    - Low Price
    - Volume
    - 20-Day Moving Average
    - 50-Day Moving Average
    """)

st.markdown("## 📄 Latest Stock Data")

st.dataframe(stock.tail())

st.markdown("---")
st.markdown(
    "<center>Developed by <b>Saniya Siddiqui</b> ❤️ | Stock Market Price Prediction</center>",
    unsafe_allow_html=True
)

