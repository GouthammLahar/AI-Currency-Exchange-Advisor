import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import json
import os

# Set page config
st.set_page_config(
    page_title="AI Currency Exchange Advisor",
    page_icon="💱",
    layout="wide"
)

# API Endpoints
# You'll need to replace these with your actual API keys
FREE_CURRENCY_API_KEY = "fca_live_1fa1jx4356iMobXQImpswIQAme6tH31SxqLp0XdH"
FREE_CURRENCY_API_URL = f"https://api.freecurrencyapi.com/v1/latest?apikey=fca_live_1fa1jx4356iMobXQImpswIQAme6tH31SxqLp0XdH"
EXCHANGE_RATE_API_KEY = "f33bf2c5561b9dcc6bfbebc0"
EXCHANGE_RATE_API_URL = f"https://v6.exchangerate-api.com/v6/{EXCHANGE_RATE_API_KEY}/latest/"

# ================ API Functions ================

@st.cache_data(ttl=3600)  # Cache data for 1 hour
def fetch_current_rates(base_currency="USD"):
    """
    Fetch current exchange rates for all currencies against the base currency
    """
    url = EXCHANGE_RATE_API_URL + base_currency
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            return data["conversion_rates"]
        else:
            st.error(f"Error fetching data: {response.status_code}")
            return None
    except Exception as e:
        st.error(f"API request failed: {str(e)}")
        return None

@st.cache_data(ttl=86400)  # Cache data for 1 day
def fetch_historical_rates(base_currency="USD", days=30):
    """
    Fetch historical exchange rates for analysis
    Note: For a real application, you would use an API that provides historical data
    """
    # For demonstration, we'll simulate historical data
    current_rates = fetch_current_rates(base_currency)
    if not current_rates:
        return None
    
    # Simulate historical data with some random variation
    historical_data = {}
    today = datetime.now()
    
    for i in range(days):
        date = (today - timedelta(days=i)).strftime("%Y-%m-%d")
        daily_rates = {}
        
        for currency, rate in current_rates.items():
            # Add random variation to simulate historical changes
            random_factor = np.random.normal(1, 0.01)  # Mean=1, std=0.01
            daily_rates[currency] = rate * random_factor
            
        historical_data[date] = daily_rates
    
    return historical_data

# ================ Exchange Path Functions ================

def find_best_exchange_path(from_currency, to_currency, amount, rates):
    """
    Find the best path to exchange currencies
    """
    # Direct conversion
    direct_rate = rates[to_currency] / rates[from_currency]
    direct_result = amount * direct_rate
    
    # Check all possible intermediate currencies
    best_intermediate = None
    best_intermediate_result = direct_result
    best_path_details = {}
    
    for intermediate in rates.keys():
        if intermediate != from_currency and intermediate != to_currency:
            # Convert from source to intermediate
            rate1 = rates[intermediate] / rates[from_currency]
            intermediate_amount = amount * rate1
            
            # Convert from intermediate to destination
            rate2 = rates[to_currency] / rates[intermediate]
            final_amount = intermediate_amount * rate2
            
            if final_amount > best_intermediate_result:
                best_intermediate_result = final_amount
                best_intermediate = intermediate
                best_path_details = {
                    "step1_rate": rate1,
                    "intermediate_amount": intermediate_amount,
                    "step2_rate": rate2
                }
    
    # Return results
    if best_intermediate and best_intermediate_result > direct_result:
        return {
            "best_path": f"{from_currency} → {best_intermediate} → {to_currency}",
            "result_amount": best_intermediate_result,
            "direct_amount": direct_result,
            "savings": best_intermediate_result - direct_result,
            "savings_percentage": (best_intermediate_result / direct_result - 1) * 100,
            "intermediate_currency": best_intermediate,
            "details": best_path_details
        }
    else:
        return {
            "best_path": f"{from_currency} → {to_currency}",
            "result_amount": direct_result,
            "is_direct": True
        }

@st.cache_resource
def create_lstm_model(seq_length):
    """Create LSTM model for time series prediction"""
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def predict_best_time(from_currency, to_currency, historical_data, days_to_predict=7):
    """
    Use historical data to predict the best time to exchange in the near future
    """
    # Convert historical data to a dataframe for analysis
    dates = list(historical_data.keys())
    rates = []
    
    for date in dates:
        if from_currency in historical_data[date] and to_currency in historical_data[date]:
            rate = historical_data[date][to_currency] / historical_data[date][from_currency]
            rates.append(rate)
    
    # Create time series dataframe
    df = pd.DataFrame({'date': dates, 'rate': rates})
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # Prepare data for LSTM model
    dataset = df['rate'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)
    
    # Create sequences for LSTM
    def create_sequences(data, seq_length):
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:i + seq_length])
            y.append(data[i + seq_length])
        return np.array(X), np.array(y)
    
    # Use 10 days of data to predict the next day
    seq_length = min(10, len(scaled_data) - 1)
    X, y = create_sequences(scaled_data, seq_length)
    
    # Reshape for LSTM [samples, time steps, features]
    X = X.reshape(X.shape[0], X.shape[1], 1)
    
    # Get or create model
    model = create_lstm_model(seq_length)
    
    with st.spinner('Training prediction model...'):
        # Train model
        model.fit(X, y, epochs=25, batch_size=32, verbose=0)
        
        # Predict future rates
        last_sequence = scaled_data[-seq_length:]
        future_predictions = []
        
        current_sequence = last_sequence.reshape(1, seq_length, 1)
        for _ in range(days_to_predict):
            # Predict next day
            next_day = model.predict(current_sequence, verbose=0)[0]
            future_predictions.append(next_day[0])
            
            # Update sequence for next prediction
            current_sequence = np.append(current_sequence[:, 1:, :], 
                                        [[next_day]], 
                                        axis=1)
        
        # Inverse transform to get actual rates
        predicted_rates = scaler.inverse_transform(
            np.array(future_predictions).reshape(-1, 1)
        ).flatten()
    
    # Find best day to exchange
    best_day_index = np.argmax(predicted_rates)
    today = datetime.now()
    
    # FIX: Convert NumPy int64 to Python int for use with timedelta
    best_date = today + timedelta(days=int(best_day_index + 1))
    
    # Historical dates and rates for plotting
    historical_dates = df['date'].tolist()
    historical_rates = df['rate'].tolist()
    
    return {
        "best_date": best_date.strftime("%Y-%m-%d"),
        "predicted_rate": predicted_rates[best_day_index],
        "current_rate": df['rate'].iloc[-1],
        "improvement": (predicted_rates[best_day_index] / df['rate'].iloc[-1] - 1) * 100,
        "predicted_dates": [(today + timedelta(days=i+1)).strftime("%Y-%m-%d") 
                           for i in range(days_to_predict)],
        "predicted_rates": predicted_rates.tolist(),
        "historical_dates": [d.strftime("%Y-%m-%d") for d in historical_dates],
        "historical_rates": historical_rates
    }

# ================ Chatbot Functions ================

def process_query(query, currencies):
    """
    Process a natural language query and extract parameters for currency exchange
    """
    query = query.lower()
    
    # Initialize default values
    from_currency = "USD"
    to_currency = "EUR"
    amount = 1000.0
    days_to_predict = 7
    query_type = "path"  # Default to finding best path
    
    # Extract currencies from query
    for currency in currencies:
        curr_lower = currency.lower()
        if curr_lower in query:
            # If we find the pattern "from X to Y", set the currencies
            from_match = f"from {curr_lower}" in query or f"exchange {curr_lower}" in query
            to_match = f"to {curr_lower}" in query or f"into {curr_lower}" in query
            
            if from_match:
                from_currency = currency
            elif to_match:
                to_currency = currency
            elif not to_match and from_currency == "USD":  # If no specific pattern, set first found as from_currency
                from_currency = currency
            elif from_currency != "USD" and to_currency == "EUR":  # Set second found as to_currency
                to_currency = currency
    
    # Extract amount
    import re
    amount_matches = re.findall(r'(\d[\d,.]*)\s*(?:dollars|euros|pounds|yen|rupees|yuan|₹|€|£|¥|\$|usd|eur|gbp|jpy|inr|cny)', query)
    if amount_matches:
        try:
            # Remove commas and convert to float
            amount = float(amount_matches[0].replace(',', ''))
        except ValueError:
            amount = 1000.0
    
    # Extract days for prediction
    days_matches = re.findall(r'(\d+)\s*(?:days|day)', query)
    if days_matches:
        try:
            days_to_predict = int(days_matches[0])
            days_to_predict = max(3, min(days_to_predict, 14))  # Limit to range 3-14
        except ValueError:
            days_to_predict = 7
    
    # Determine query type
    if "when" in query or "best time" in query or "predict" in query or "forecast" in query or "future" in query:
        query_type = "time"
    
    return {
        "from_currency": from_currency,
        "to_currency": to_currency,
        "amount": amount,
        "days_to_predict": days_to_predict,
        "query_type": query_type
    }

def generate_chatbot_response(query_params, rates, historical_data=None):
    """
    Generate a response based on processed query parameters
    """
    from_currency = query_params["from_currency"]
    to_currency = query_params["to_currency"]
    amount = query_params["amount"]
    
    if query_params["query_type"] == "path":
        # Find best exchange path
        result = find_best_exchange_path(from_currency, to_currency, amount, rates)
        
        if "is_direct" not in result or not result["is_direct"]:
            response = (
                f"💰 I found a better way to exchange your {amount} {from_currency}!\n\n"
                f"Best path: **{result['best_path']}**\n\n"
                f"You'll get **{result['result_amount']:.2f} {to_currency}** instead of "
                f"**{result['direct_amount']:.2f} {to_currency}** from direct conversion.\n\n"
                f"That's a savings of **{result['savings']:.2f} {to_currency}** ({result['savings_percentage']:.2f}%)!"
            )
        else:
            direct_rate = rates[to_currency] / rates[from_currency]
            response = (
                f"I analyzed the exchange rates for {from_currency} to {to_currency}.\n\n"
                f"The best way is direct conversion: **{from_currency} → {to_currency}**\n\n"
                f"For {amount} {from_currency}, you'll get **{result['result_amount']:.2f} {to_currency}**.\n\n"
                f"Current rate: 1 {from_currency} = {direct_rate:.4f} {to_currency}"
            )
    else:
        # Predict best time
        if historical_data:
            prediction = predict_best_time(
                from_currency, 
                to_currency, 
                historical_data,
                query_params["days_to_predict"]
            )
            
            response = (
                f"📈 Based on my analysis, the best time to exchange your {from_currency} to {to_currency} "
                f"would be on **{prediction['best_date']}**.\n\n"
                f"The predicted rate is **1 {from_currency} = {prediction['predicted_rate']:.4f} {to_currency}**.\n\n"
                f"This is {prediction['improvement']:.2f}% better than the current rate of {prediction['current_rate']:.4f}."
            )
        else:
            response = "I couldn't access historical data to make time-based predictions. Please try again later."
    
    return response

# ================ Streamlit UI ================

def main():
    st.title("🌎 AI-Powered Currency Exchange Advisor")
    
    # List of common currencies
    currencies = ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", 
                 "CHF", "CNY", "HKD", "NZD", "SEK", "KRW", 
                 "SGD", "NOK", "MXN", "INR", "RUB", "ZAR", 
                 "TRY", "BRL", "PLN"]
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Find Best Exchange Path", "Best Time to Exchange", "Chat Assistant"])
    
    with tab1:
        st.header("Find the Optimal Currency Exchange Path")
        st.markdown("""
        This tool helps you find the best way to exchange your money, 
        either directly or through an intermediate currency to maximize your exchange rate.
        """)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            from_currency = st.selectbox("From Currency", currencies, index=0, key="from_curr_path")
        
        with col2:
            to_currency = st.selectbox("To Currency", currencies, index=1, key="to_curr_path")
        
        with col3:
            amount = st.number_input("Amount to Exchange", min_value=1.0, value=1000.0, step=100.0)
        
        if st.button("Find Best Path", key="find_path_btn"):
            with st.spinner("Calculating best exchange path..."):
                # Fetch current rates
                rates = fetch_current_rates(from_currency)
                
                if rates:
                    # Find best path
                    result = find_best_exchange_path(from_currency, to_currency, amount, rates)
                    
                    # Display result in an expander
                    with st.expander("Exchange Path Results", expanded=True):
                        # Create columns for the result display
                        res_col1, res_col2 = st.columns([3, 2])
                        
                        with res_col1:
                            st.subheader("Best Exchange Path")
                            st.info(f"**{result['best_path']}**")
                            
                            st.metric(
                                label=f"Final Amount ({to_currency})", 
                                value=f"{result['result_amount']:.2f}",
                                delta=f"{result.get('savings', 0):.2f}" if 'savings' in result else None
                            )
                            
                            if "is_direct" not in result or not result["is_direct"]:
                                st.markdown(f"""
                                - Direct conversion would give: **{result['direct_amount']:.2f} {to_currency}**
                                - Your savings: **{result['savings']:.2f} {to_currency}** ({result['savings_percentage']:.2f}%)
                                """)
                        
                        with res_col2:
                            # If using intermediate currency, show flow chart
                            if "is_direct" not in result or not result["is_direct"]:
                                st.markdown("### Exchange Flow")
                                
                                # Create a simple flow diagram
                                flow_data = f"""
                                ```mermaid
                                graph LR
                                    A[{from_currency}: {amount:.2f}] --> B[{result['intermediate_currency']}: {result['details']['intermediate_amount']:.2f}]
                                    B --> C[{to_currency}: {result['result_amount']:.2f}]
                                    style A fill:#f9f9f9,stroke:#333,stroke-width:2px
                                    style B fill:#d4f1f9,stroke:#333,stroke-width:2px
                                    style C fill:#d5f5e3,stroke:#333,stroke-width:2px
                                ```
                                """
                                st.markdown(flow_data)
                            else:
                                st.markdown("### Exchange Rate")
                                st.markdown(f"**1 {from_currency} = {rates[to_currency] / rates[from_currency]:.4f} {to_currency}**")
                                
                            # Show current date and time
                            st.caption(f"Rates as of {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                else:
                    st.error("Failed to fetch exchange rates. Please check your API key and connection.")
    
    with tab2:
        st.header("Predict the Best Time to Exchange")
        st.markdown("""
        This tool uses machine learning to predict future exchange rates and 
        recommends the best time to exchange your money in the coming days.
        """)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            from_currency_time = st.selectbox("From Currency", currencies, index=0, key="from_curr_time")
        
        with col2:
            to_currency_time = st.selectbox("To Currency", currencies, index=1, key="to_curr_time")
            
        with col3:
            days_to_predict = st.slider("Days to Predict", min_value=3, max_value=14, value=7)
        
        if st.button("Predict Best Time", key="predict_time_btn"):
            with st.spinner("Analyzing exchange rates and predicting future trends..."):
                # Fetch historical data (for a real app, use actual historical API)
                historical_data = fetch_historical_rates(from_currency_time, days=90)
                
                if historical_data:
                    # Predict best time
                    prediction = predict_best_time(
                        from_currency_time, 
                        to_currency_time, 
                        historical_data,
                        days_to_predict
                    )
                    
                    # Display prediction results
                    with st.expander("Prediction Results", expanded=True):
                        # Create columns for the prediction display
                        pred_col1, pred_col2 = st.columns([2, 3])
                        
                        with pred_col1:
                            st.subheader("Best Time to Exchange")
                            st.info(f"**{prediction['best_date']}**")
                            
                            st.metric(
                                label=f"Predicted Rate (1 {from_currency_time} to {to_currency_time})", 
                                value=f"{prediction['predicted_rate']:.4f}",
                                delta=f"{prediction['improvement']:.2f}%" 
                            )
                            
                            st.markdown(f"""
                            - Current rate: **{prediction['current_rate']:.4f}**
                            - Potential improvement: **{prediction['improvement']:.2f}%**
                            """)
                            
                        with pred_col2:
                            # Create interactive chart
                            fig = go.Figure()
                            
                            # Add historical data
                            fig.add_trace(go.Scatter(
                                x=prediction['historical_dates'][-30:],  # Show last 30 days
                                y=prediction['historical_rates'][-30:],
                                mode='lines',
                                name='Historical Rates',
                                line=dict(color='blue', width=2)
                            ))
                            
                            # Add predicted data
                            fig.add_trace(go.Scatter(
                                x=prediction['predicted_dates'],
                                y=prediction['predicted_rates'],
                                mode='lines+markers',
                                name='Predicted Rates',
                                line=dict(color='green', width=2, dash='dash'),
                                marker=dict(size=8)
                            ))
                            
                            # Highlight best day
                            best_index = prediction['predicted_rates'].index(prediction['predicted_rate'])
                            fig.add_trace(go.Scatter(
                                x=[prediction['predicted_dates'][best_index]],
                                y=[prediction['predicted_rate']],
                                mode='markers',
                                name='Best Day',
                                marker=dict(color='red', size=12, symbol='star')
                            ))
                            
                            # Update layout
                            fig.update_layout(
                                title=f"Exchange Rate Forecast: {from_currency_time} to {to_currency_time}",
                                xaxis_title="Date",
                                yaxis_title=f"Exchange Rate (1 {from_currency_time} to {to_currency_time})",
                                hovermode="x unified"
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("Failed to fetch historical data. Please check your API key and connection.")
    
    with tab3:
        st.header("💬 Currency Exchange Assistant")
        st.markdown("""
        Ask me anything about currency exchange! I can help you find the best exchange path 
        or predict the best time to exchange your money.
        """)
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": "Hello! I'm your Currency Exchange Assistant. How can I help you today? You can ask me questions like:\n\n- What's the best way to exchange 1000 USD to EUR?\n- When should I exchange 500 GBP to JPY in the next 10 days?\n- Find me the best exchange path for 2000 CAD to INR."}
            ]
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Get user input
        if prompt := st.chat_input("Ask me about currency exchange..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Process query to extract parameters
                    query_params = process_query(prompt, currencies)
                    
                    # Fetch current rates
                    rates = fetch_current_rates(query_params["from_currency"])
                    
                    if rates:
                        # If time prediction, fetch historical data
                        historical_data = None
                        if query_params["query_type"] == "time":
                            historical_data = fetch_historical_rates(query_params["from_currency"], days=90)
                        
                        # Generate response
                        response = generate_chatbot_response(query_params, rates, historical_data)
                        st.markdown(response)
                        
                        # If query is about best time, show chart
                        if query_params["query_type"] == "time" and historical_data:
                            prediction = predict_best_time(
                                query_params["from_currency"],
                                query_params["to_currency"],
                                historical_data,
                                query_params["days_to_predict"]
                            )
                            
                            fig = go.Figure()
                            
                            # Add historical data
                            fig.add_trace(go.Scatter(
                                x=prediction['historical_dates'][-30:],
                                y=prediction['historical_rates'][-30:],
                                mode='lines',
                                name='Historical Rates',
                                line=dict(color='blue', width=2)
                            ))
                            
                            # Add predicted data
                            fig.add_trace(go.Scatter(
                                x=prediction['predicted_dates'],
                                y=prediction['predicted_rates'],
                                mode='lines+markers',
                                name='Predicted Rates',
                                line=dict(color='green', width=2, dash='dash'),
                                marker=dict(size=8)
                            ))
                            
                            # Highlight best day
                            best_index = prediction['predicted_rates'].index(prediction['predicted_rate'])
                            fig.add_trace(go.Scatter(
                                x=[prediction['predicted_dates'][best_index]],
                                y=[prediction['predicted_rate']],
                                mode='markers',
                                name='Best Day',
                                marker=dict(color='red', size=12, symbol='star')
                            ))
                            
                            # Update layout
                            fig.update_layout(
                                title=f"Exchange Rate Forecast",
                                xaxis_title="Date",
                                yaxis_title=f"Exchange Rate",
                                height=400
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.error("Sorry, I couldn't fetch current exchange rates. Please try again later.")
                        response = "I'm having trouble accessing current exchange rates. Please check your internet connection or try again later."
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Add footer
    st.markdown("---")
    st.caption("AI-Powered Currency Exchange Advisor | Built with Streamlit | Data from Exchange Rate API")
    
    # Sidebar with additional info
    with st.sidebar:
        st.header("About This Website")
        st.markdown("""
        This AI-powered application helps you:
        
        1. **Find the optimal path** to exchange currencies
        2. **Predict the best time** to exchange money
        3. **Chat with our assistant** for personalized advice
        
        The application uses machine learning to analyze currency trends and make predictions.
        """)
        
        # Example queries for the chatbot
        st.subheader("Example Chat Queries")
        st.info("""
        Try asking the assistant:
        
        - "What's the best way to exchange 500 USD to EUR?"
        - "When should I exchange 1000 JPY to GBP in the next 7 days?"
        - "Find the best exchange path for 2500 INR to USD"
        - "Should I exchange 300 EUR to CAD now or wait?"
        """)

if __name__ == "__main__":
    main()