from app.databse import Base
from sqlalchemy import func,Integer, Column, String, DateTime, Boolean, ForeignKey


class Users(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True, index=True,autoincrement=True)
    email = Column(String, index=True, unique=True, nullable=False)
    hashed_passwrod = Column(String, nullable=False)
    created_at = Column(DateTime,server_default=func.now())


class Watchlist(Base):

    __tablename__ = 'watchlist'

    id = Column(Integer, primary_key=True,autoincrement=True)
    user_id = Column(Integer, ForeignKey('users.id'),nullable=False)
    ticker = Column(String,nullable=False)
    added_at = Column(DateTime,server_default=func.now())

