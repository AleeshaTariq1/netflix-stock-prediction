import pandas as pd
import numpy as np
import yfinance as yf
from textblob import TextBlob
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# ── 1. Fetch Historical Stock Data ──────────────────────────────
def fetch_stock_data(ticker='NFLX', period='2y'):
    df = yf.download(ticker, period=period)
    df['Return']    = df['Close'].pct_change()
    df['Direction'] = (df['Return'] > 0).astype(int)   # 1=Up, 0=Down

    # Technical features
    df['MA5']  = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['STD20']= df['Close'].rolling(20).std()
    df['RSI']  = compute_rsi(df['Close'])
    df.dropna(inplace=True)
    return df

def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss
    return 100 - (100 / (1 + rs))

# ── 2. Sentiment Scoring (NLP) ──────────────────────────────────
SAMPLE_HEADLINES = [
    "Netflix subscriber growth beats expectations",
    "Netflix loses subscribers for first time in decade",
    "Netflix raises prices amid strong content lineup",
    "Netflix faces stiff competition from Disney and HBO",
    "Netflix ad-supported tier gains millions of users",
]

def get_sentiment_score(headlines):
    scores = [TextBlob(h).sentiment.polarity for h in headlines]
    return np.mean(scores)

# ── 3. Train Model ───────────────────────────────────────────────
def train_model(df):
    features = ['MA5', 'MA20', 'STD20', 'RSI', 'Volume']
    X = df[features]
    y = df['Direction']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.2%}")
    print(classification_report(y_test, preds, target_names=['Down','Up']))
    return model, X_test, y_test

# ── 4. Predict Next-Day Direction ────────────────────────────────
def predict_next_day(model, df):
    features  = ['MA5', 'MA20', 'STD20', 'RSI', 'Volume']
    latest    = df[features].iloc[[-1]]
    direction = model.predict(latest)[0]
    sentiment = get_sentiment_score(SAMPLE_HEADLINES)

    print(f"\n── Next-Day Prediction ──")
    print(f"Model signal : {'UP ▲' if direction == 1 else 'DOWN ▼'}")
    print(f"Sentiment    : {sentiment:+.3f}  ({'Positive' if sentiment > 0 else 'Negative'})")
    combined = 'UP ▲' if (direction == 1 and sentiment > 0) else 'DOWN ▼'
    print(f"Combined call: {combined}")

if __name__ == '__main__':
    print("Fetching Netflix data...")
    df    = fetch_stock_data('NFLX')
    model, X_test, y_test = train_model(df)
    predict_next_day(model, df)
