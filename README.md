# StockSignal API

A FastAPI backend that serves a PyTorch model to give **Buy / Hold / Sell** signals for stocks, with JWT login, a PostgreSQL watchlist, and live data from yfinance.

This is a **working end-to-end ML pipeline with an honest evaluation**, not an accurate predictor. The model does not beat a simple baseline (see [Results](#results)).

> ⚠️ **Not financial advice.** This is a learning project. Do not use these signals to trade.

---

## What it does

- Users register and log in (JWT tokens).
- Anyone can look up a stock's latest data and price history.
- Logged-in users can save stocks to a personal watchlist.
- `GET /signal/{ticker}` downloads recent prices, builds 5 features, runs the trained model, and returns a signal with a confidence score.
- `GET /watchlist/signals` returns signals for every stock in the user's watchlist.

## Demo

🎥 _Demo video coming soon._

## Tech stack

- **Language:** Python 3.12
- **ML:** PyTorch, scikit-learn (StandardScaler), pandas, NumPy
- **API:** FastAPI, Uvicorn
- **Database:** PostgreSQL, SQLAlchemy
- **Auth:** JWT (python-jose), bcrypt
- **Data:** yfinance

## Architecture

```
GET /signal/AAPL
      │
      ▼
yfinance ── download ~6 months of daily prices
      │
      ▼
build features ── 5 features for the latest day (same math as training)
      │
      ▼
clean data ── reject the request if the latest row has NaN or inf
      │
      ▼
StandardScaler ── saved from training, loaded once at startup
      │
      ▼
PyTorch model ── loaded once at startup, eval mode, no_grad
      │
      ▼
softmax ── 3 probabilities → signal + confidence + disclaimer
```

## Project structure

```
├── app/
│   ├── main.py                 # FastAPI app, routes, loads model + scaler at startup
│   ├── services.py             # yfinance fetching, watchlist logic, predict_signal()
│   ├── features.py             # build_features(), get_latest_features()
│   ├── mnl_model.py            # PyTorch model class (5 → 32 → 16 → 3)
│   ├── models.py               # SQLAlchemy database tables
│   ├── schema.py               # Pydantic request/response schemas
│   ├── databse.py              # Database connection
│   ├── auth.py                 # Password hashing, JWT create/verify
│   ├── stocksignal_model.pth   # Trained model weights (state_dict)
│   └── scaler.pkl              # Fitted StandardScaler from training
├── week8.ipynb                 # Training notebook (data, features, labels, training, evaluation)
├── week8_model.py              # Training code as a script
├── requirements.txt
└── .env.example
```

### Model files

- **`stocksignal_model.pth`**: the trained model's weights, saved with `torch.save(model.state_dict(), ...)`.
- **`scaler.pkl`**: the `StandardScaler` fitted on the training data, saved with `joblib`.

Both files must come from the **same training run**. To retrain, run `week8.ipynb` top to bottom and copy both new files into `app/`.

## How to run it locally

**1. Clone the repo**
```bash
git clone https://github.com/fahadshaikh876/stocksignal-ml-api.git
cd stocksignal-ml-api
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install the packages**
```bash
pip install -r requirements.txt
```

**4. Create the database**
Create an empty PostgreSQL database (for example `stocksignal`). The app creates the tables itself on startup.

**5. Create a `.env` file** in the project folder (see below).

**6. Start the app**
```bash
uvicorn app.main:app --reload
```

**7. Open the docs** at http://127.0.0.1:8000/docs to try every endpoint.

## Environment variables

Copy `.env.example` to `.env` and fill in your own values:

| Variable | What it is |
|---|---|
| `SECRET_KEY` | Secret used to sign JWT tokens. Make one with `python -c "import secrets; print(secrets.token_hex(32))"` |
| `DB_PASSWORD` | Your PostgreSQL password |
| `DB_HOST` | Database host, usually `localhost` |
| `DB_NAME` | Name of the database you created |

The app connects as the `postgres` user on port `5432`.

## Endpoints

| Method | Endpoint | Login needed | What it does |
|---|---|---|---|
| POST | `/register` | No | Create an account |
| POST | `/login` | No | Log in and get a JWT token |
| GET | `/stock/{ticker}` | No | Latest stock data |
| GET | `/stock/{ticker}/history` | No | Price history |
| POST | `/watchlist` | Yes | Save a stock to your watchlist |
| GET | `/watchlist` | Yes | List your saved stocks |
| GET | `/signal/{ticker}` | No | Buy/Hold/Sell signal + confidence |
| GET | `/watchlist/signals` | Yes | Signals for all your saved stocks |

For endpoints that need login, send the token as a header: `Authorization: Bearer <token>`.

## Example

**Request**
```bash
curl http://127.0.0.1:8000/signal/GOOGL
```

**Response**
```json
{
  "signal": "Buy",
  "confidence": 0.577,
  "probabilities": {
    "Sell": 0.161,
    "Hold": 0.262,
    "Buy": 0.577
  },
  "date": "2026-11-30",
  "ticker": "GOOGL",
  "disclaimer": "Not financial advice. This is a learning project. The model is about 45% accurate, which is worse than always guessing Buy, so do not use these signals to trade."
}
```

`/watchlist/signals` returns `{"results": [...], "disclaimer": "..."}`. If one ticker fails, its entry shows an `issue` message instead of a signal, and the other tickers still work.

## The model

**Data:** daily AAPL prices from 2015 to 2024, downloaded with yfinance.

**Features (5):**

| Feature | Simple meaning |
|---|---|
| `close_vs_ma7` | Today's price compared with its 7-day average |
| `close_vs_ma21` | Today's price compared with its 21-day average |
| `ma7_vs_ma21` | Short-term trend compared with longer-term trend |
| `rsi` | 0–100 score of how strongly the price has been rising or falling lately (14-day) |
| `volume_change` | How much trading volume changed since the day before |

**Labels:** the price change over the **next 5 trading days**:
- more than +1% → **Buy**
- less than −1% → **Sell**
- otherwise → **Hold**

**Split:** chronological (no shuffling). The first 80% of days are for training and the rest for testing, with a 5-day gap so the test labels don't overlap the training data.

**Scaling:** `StandardScaler`, fitted on the training data only.

**Model:** feed-forward neural network, 5 → 32 → 16 → 3 with ReLU, trained with CrossEntropyLoss and Adam. Softmax is applied at prediction time to get the confidence.

## Results

| Model | Test accuracy |
|---|---|
| **StockSignal NN** | **~45%** |
| Logistic regression baseline | ~44% |
| Always predict "Buy" | ~48% |

**What this means:** the neural network is about the same as logistic regression and **worse than always guessing Buy**. It mostly predicts Buy. So these 5 price features don't give the model a real edge in predicting 5-day moves.

**What the project does show:** a complete ML pipeline, including data collection, feature engineering, leak-free time-based splitting, baseline comparison, saving and loading the model and scaler, matching training and serving features exactly, and serving predictions through an authenticated API.

## Limitations

- Trained on **one stock (AAPL)** but used for any ticker.
- Only **5 simple price-based features**.
- Accuracy is **below the always-Buy baseline**, and the model mostly predicts Buy.
- Signals are for the **latest closed trading day**, not live prices.
- Depends on **yfinance**, an unofficial data source that can change or rate-limit.
- Downloads fresh data on **every request**, so watchlists with many stocks are slow.
- No automated tests yet, and not deployed.

## Future improvements

1. **Fix the "always Buy" habit** with class weights, so Sell and Hold count more during training.
2. **Train on many stocks**, not just AAPL, so the model learns more general patterns.
3. **Add more features**, like volatility and overall market trend (e.g. the S&P 500).
4. **Better evaluation:** per-class results and a confusion matrix, not just accuracy.
5. **Add tests** with pytest for the feature function and the endpoints.
6. **Cache recent yfinance data** for a short time to make repeated requests faster.

## Disclaimer

This project is for learning only. It is **not financial advice**, and the signals should not be used to make real trades.
