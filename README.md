# Stock Price Prediction

A Flask web application that displays stock/cryptocurrency price predictions using an LSTM (Long Short-Term Memory) model.

## Features
- Select a supported asset: Bitcoin (BTC), Apple (AAPL), Microsoft (MSFT), Google (GOOGL), or Amazon (AMZN).
- Choose a date range.
- Retrieve historical closing-price data using Yahoo Finance (`yfinance`).
- Prepare time-series data with MinMaxScaler.
- Train or load an LSTM model.
- Display actual and predicted prices in a chart.

## Tech Stack
- Python
- Flask and Flask-Login
- TensorFlow / Keras
- NumPy, Pandas, scikit-learn
- yfinance
- Matplotlib

## Project Structure
```text
STOCK_PRICE_FINAL/
├── app.py
├── requirements.txt
├── models/
│   ├── AAPL_lstm.h5
│   └── BTC-USD_lstm.h5
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── login.html
│   └── result.html
└── screen/
    └── application screenshots
```

## Run Locally
1. Install Python 3.10 or 3.11.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment:

   **Windows**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:
   ```bash
   python app.py
   ```

6. Open `http://127.0.0.1:5000/` in your browser.

## Demo Login
The current source code contains a demo login check with:
- Username: `admin`
- Password: `password`

**Security note:** This is only a hard-coded demonstration login. Change or remove it before deploying the application or using real accounts. Do not commit real passwords, API keys, or secret keys to GitHub.

## Important Notes
- An internet connection is required to retrieve market data from Yahoo Finance.
- The included `.h5` model files are pre-trained model files used by the application when present.
- Model predictions are experimental and are not financial advice or a guarantee of future market prices.
