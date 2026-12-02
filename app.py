import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
import io
import base64
import os

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)

# Create models directory
if not os.path.exists('models'):
    os.makedirs('models')

class User(UserMixin):
    def __init__(self, id):
        self.id = id

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)

def get_stock_data(ticker, start_date, end_date):
    try:
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
        if data.empty:
            raise ValueError(f"No data retrieved for {ticker}")
        return data['Close']
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def prepare_data(data, look_back=60):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
    
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[0:train_size], X[train_size:]
    y_train, y_test = y[0:train_size], y[train_size:]
    
    return X_train, X_test, y_train, y_test, scaler

def build_model(look_back=60):
    model = Sequential()
    model.add(Input(shape=(look_back, 1)))
    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=25))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_or_load_model(ticker, X_train, y_train, look_back):
    model_path = f'models/{ticker}_lstm.h5'
    if os.path.exists(model_path):
        return load_model(model_path)
    model = build_model(look_back)
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
    model.save(model_path)
    return model

def create_plot(price_data, y_test, predictions, ticker):
    fig = plt.figure(figsize=(12, 6))
    plt.plot(price_data.index[-len(y_test):], y_test, label='Actual Price')
    plt.plot(price_data.index[-len(predictions):], predictions, label='Predicted Price')
    plt.title(f'{ticker} Price Prediction')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.xticks(rotation=45)
    
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    plt.close(fig)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    return f'data:image/png;base64,{plot_url}'

@app.route('/', methods=['GET', 'POST'])
def index():
    current_year = datetime.now().strftime('%Y')
    tickers = {
        'BTC-USD': 'Bitcoin (BTC)',
        'AAPL': 'Apple (AAPL)',
        'MSFT': 'Microsoft (MSFT)',
        'GOOGL': 'Google (GOOGL)',
        'AMZN': 'Amazon (AMZN)'
    }
    
    if request.method == 'POST':
        start_date = request.form.get('start_date')
        end_date = request.form.get('end_date')
        ticker = request.form.get('ticker')
        
        if ticker not in tickers:
            return render_template('index.html', 
                                 error="Invalid ticker selected",
                                 plot_url=None,
                                 rmse=None,
                                 latest_price=None,
                                 latest_prediction=None,
                                 current_year=current_year,
                                 tickers=tickers,
                                 selected_ticker=ticker)
        
        try:
            start = datetime.strptime(start_date, '%Y-%m-%d')
            end = datetime.strptime(end_date, '%Y-%m-%d')
            if start >= end:
                return render_template('index.html', 
                                     error="Start date must be before end date",
                                     plot_url=None,
                                     rmse=None,
                                     latest_price=None,
                                     latest_prediction=None,
                                     current_year=current_year,
                                     tickers=tickers,
                                     selected_ticker=ticker)
            if (end - start).days < 61:
                return render_template('index.html', 
                                     error="Date range must be at least 61 days",
                                     plot_url=None,
                                     rmse=None,
                                     latest_price=None,
                                     latest_prediction=None,
                                     current_year=current_year,
                                     tickers=tickers,
                                     selected_ticker=ticker)
        except ValueError:
            return render_template('index.html', 
                                 error="Invalid date format. Use YYYY-MM-DD",
                                 plot_url=None,
                                 rmse=None,
                                 latest_price=None,
                                 latest_prediction=None,
                                 current_year=current_year,
                                 tickers=tickers,
                                 selected_ticker=ticker)

        price_data = get_stock_data(ticker, start_date, end_date)
        
        if price_data is None or len(price_data) < 61:
            return render_template('index.html', 
                                 error=f"Unable to fetch {tickers[ticker]} price data or insufficient data (need at least 61 days)",
                                 plot_url=None,
                                 rmse=None,
                                 latest_price=None,
                                 latest_prediction=None,
                                 current_year=current_year,
                                 tickers=tickers,
                                 selected_ticker=ticker)
        
        look_back = 60
        X_train, X_test, y_train, y_test, scaler = prepare_data(price_data, look_back)
        
        try:
            model = train_or_load_model(ticker, X_train, y_train, look_back)
            predictions_scaled = model.predict(X_test)
            predictions = scaler.inverse_transform(predictions_scaled)
            y_test_original = scaler.inverse_transform([y_test])[0]
        except Exception as e:
            return render_template('index.html', 
                                 error=f"Model training failed: {e}",
                                 plot_url=None,
                                 rmse=None,
                                 latest_price=None,
                                 latest_prediction=None,
                                 current_year=current_year,
                                 tickers=tickers,
                                 selected_ticker=ticker)
        
        rmse = np.sqrt(np.mean((predictions - y_test_original) ** 2))
        plot_url = create_plot(price_data, y_test_original, predictions, tickers[ticker])
        
        latest_price = float(price_data.iloc[-1].iloc[0]) if not price_data.empty else None
        latest_prediction = float(predictions[-1][0]) if len(predictions) > 0 else None
        
        return render_template('index.html', 
                             plot_url=plot_url,
                             rmse=float(rmse),
                             latest_price=latest_price,
                             latest_prediction=latest_prediction,
                             error=None,
                             start_date=start_date,
                             end_date=end_date,
                             current_year=current_year,
                             tickers=tickers,
                             selected_ticker=ticker)
    
    default_end = datetime.now().strftime('%Y-%m-%d')
    default_start = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    return render_template('index.html', 
                         plot_url=None,
                         rmse=None,
                         latest_price=None,
                         latest_prediction=None,
                         error=None,
                         start_date=default_start,
                         end_date=default_end,
                         current_year=current_year,
                         tickers=tickers,
                         selected_ticker='BTC-USD')

@app.route('/validate', methods=['POST'])
def validate():
    username = request.form.get('username')
    password = request.form.get('password')
    if username == 'admin' and password == 'password':  # Replace with secure authentication
        user = User(username)
        login_user(user)
        return redirect('/index')
    return render_template('login.html', msg='Invalid credentials')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect('/')

@app.route('/open')
@login_required
def open():
    ticker = 'BTC-USD'
    data = yf.download(ticker, start='2024-01-01', end='2025-04-17', progress=False)
    fig = plt.figure(figsize=(12, 6))
    plt.plot(data.index, data['Open'], label='Open Price')
    plt.title(f'{ticker} Open Price')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    plt.close(fig)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    return render_template('admin.html', path=f'data:image/png;base64,{plot_url}')

# Add similar routes for /close, /high, /low, /volume, /future

if __name__ == '__main__':
    app.run(debug=True)