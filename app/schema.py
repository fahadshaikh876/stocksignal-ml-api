from pydantic import BaseModel, ConfigDict
from datetime import datetime
1

class UserCreate(BaseModel):
    email:str
    password:str

class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email:str
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

# class UserLogin(BaseModel):
#     email: str
#     password:str


class WatchlistCreate(BaseModel):
    ticker : str


class WatchlistOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id : int
    ticker : str
    added_at : datetime

class StockPrice(BaseModel):
    ticker:str
    price:float
    previous_close: float
    change:float
    change_percentage:float

class HistoryItem(BaseModel):
    date:datetime
    open:float
    high:float
    low:float
    close:float
    volume:int

class StockHistory(BaseModel):
    ticker:str
    history:list[HistoryItem]