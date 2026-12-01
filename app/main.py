from fastapi import FastAPI,Depends, HTTPException
from app import models, services,schema
import torch
from app.databse import get_db, engine, create_table
from sqlalchemy.orm import Session
from app.auth import *
from app.ml_model import NewModel
from pathlib import Path
import joblib
app = FastAPI()

create_table()

MODEL_PATH = Path(__file__).parent / "stocksignal_model.pth"

model = NewModel(5, 32, 16, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()



SCALER_PATH = Path(__file__).parent / "scaler.pkl"
scaler = joblib.load(SCALER_PATH)

with torch.no_grad():
    test = model(torch.rand(1,5))
    print(test)
print(scaler.mean_)

@app.post('/register',response_model=schema.UserOut)
def register(user:schema.UserCreate, db:Session = Depends(get_db)):
    return services.create_user(db, user)

@app.post('/login', response_model=schema.Token)
def login(crediantials: schema.UserCreate, db: Session = Depends(get_db)):
    return services.Login(db, crediantials)


@app.post('/watchlist', response_model=schema.WatchlistOut)
def add_watchlist(ticker: schema.WatchlistCreate, db:Session = Depends(get_db), user:models.Users= Depends(get_current_user)):
    return services.add_to_watchlist(db, ticker, user)

@app.get('/watchlist', response_model=list[schema.WatchlistOut])
def get_watchlist(db:Session = Depends(get_db), user : models.Users = Depends(get_current_user) ):
    return services.get_watchlist(db, user)


@app.get('/stock/{ticker}',response_model=schema.StockPrice)
def get_stock_price(ticker:str):
    return services.get_stock_price(ticker)

@app.get('/stock/{ticker}/history', response_model=schema.StockHistory)
def get_stock_history(ticker:str):
    return services.get_stock_history(ticker)

disclaimer = "this is not accurate results as model is weak, its just leaning"

@app.get('/signal/{ticker}')
def get_signal(ticker:str):
    df = services.stockdata(ticker)
    try:
        results = services.predict_signal(df, model, scaler)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    results['ticker'] = ticker.upper()
    results['disclaimer'] = disclaimer
    return results


@app.get('/watchlist/signals')
def watchlist_signals(db:Session = Depends(get_db),user:models.Users = Depends(get_current_user)):
    
    tickers = services.get_watchlist(db, user)

    predictions = []
    for ticker in tickers:
        

        try:
            signal = get_signal(ticker.ticker)
            del signal['disclaimer']
            predictions.append(signal)
        except HTTPException as e:
            predictions.append({'ticker':ticker.ticker, 'issue':e.detail})
    predictions.pop(0)
    return {'results':predictions,'disclaimer': disclaimer}
