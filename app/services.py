from sqlalchemy.orm import Session
from fastapi import HTTPException
from app import models as md
from app.schema import UserCreate, WatchlistCreate
from app.auth import create_access_token, hash_password, verify_password
import yfinance as yf
from app.features import get_latest_features
import torch


def create_user(db:Session, user:UserCreate)->md.Users:
    old_user = db.query(md.Users).filter(md.Users.email == user.email).first()

    if old_user:
        raise HTTPException(status_code=400, detail='email already taken')
    
    hashpasswrd = hash_password(user.password)
    new_user = md.Users(email = user.email, hashed_passwrod = hashpasswrd)

    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

def Login(db:Session,crediantials:UserCreate):
   
    check = db.query(md.Users).filter(md.Users.email == crediantials.email).first()
    if not check or not verify_password(crediantials.password, check.hashed_passwrod):
        raise HTTPException(401,detail='incorect user or password')
    access_token = create_access_token(data={'sub':crediantials.email})
    return {'access_token': access_token, 'token_type':'bearer'}



def validate_ticker(ticker:str):

    try:
        data = yf.Ticker(ticker).history(period= '5d')
    except HTTPException:
        raise HTTPException(503, 'service down')

    if data.empty:
        raise HTTPException(404, 'incorrect ticker')


def add_to_watchlist(db:Session, data: WatchlistCreate, user :md.Users):
    validate_tikcer = validate_ticker(data.ticker)
    existing = db.query(md.Watchlist).filter(md.Watchlist.user_id == user.id,
                                             md.Watchlist.ticker == data.ticker
                                             ).first()
    if existing:
        raise HTTPException(400, 'already there')
    item = md.Watchlist(ticker = data.ticker, user_id = user.id)

    db.add(item)
    db.commit()
    db.refresh(item)
    return item

def get_watchlist(db:Session, user : md.Users):
    return db.query(md.Watchlist).filter(md.Watchlist.user_id == user.id).order_by(md.Watchlist.added_at.desc()).all()


def get_stock_price(ticker:str):
    ticker = ticker.strip().upper()
    try:
        data = yf.Ticker(ticker).history(period="5d")
    except Exception:
        raise HTTPException(503, "Stock service unavailable")

    if len(data)<2:
        raise HTTPException(404, 'not enough data')
    
    price = float(data["Close"].iloc[-1])
    previous_close = float(data["Close"].iloc[-2])
    change = price - previous_close
    change_percentage = change / previous_close * 100

    return {'ticker':ticker, 'price':round(price,2), 'previous_close':round(previous_close,2), 'change':round(change,2),'change_percentage': round(change_percentage,2)}


def get_stock_history(ticker:str):
    ticker = ticker.strip().upper()
    try:
        data = yf.Ticker(ticker).history(period='1mo')
    except Exception:
        raise HTTPException(503, 'service down')

    if data.empty:
        raise HTTPException(404,'data not available')

    history = []
    for index, row in data.iterrows():
        history.append({'date':index.to_pydatetime(),
                   'open':round(row['Open'],2)
                   ,'high':round(row['High'],2)
                   ,'low':round(row['Low'],2)
                   ,'close':round(row['Close'],2)
                   ,'volume':int(row['Volume'])})

    return {'ticker':ticker, 'history':history}
 

def stockdata(ticker: str):
    ticker = ticker.strip().upper()
    df = yf.download(ticker,period = '6mo', progress=False)
    return df

def predict_signal(df, model, scaler):
    row = get_latest_features(df)
    scaled = scaler.transform(row)
    tensor = torch.tensor(scaled,dtype=torch.float32)

    with torch.no_grad():
        scores = model(tensor)
    probs = torch.softmax(scores,dim=1)
    probs = probs[0]

    idx = probs.argmax().item()
    labels = ["Sell", "Hold", "Buy"]
    signal = labels[idx]
    confidence = probs[idx].item()

    return {
        'signal':signal,
        'confidence':confidence,
        "probabilities": {
            "Sell": round(probs[0].item(), 3),
            "Hold": round(probs[1].item(), 3),
            "Buy": round(probs[2].item(), 3),
        },
        "date": str(row.index[-1].date()),
    }





