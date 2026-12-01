from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from urllib.parse import quote_plus
from dotenv import load_dotenv
import os

load_dotenv()

password = quote_plus(os.getenv("DB_PASSWORD"))
host = os.getenv("DB_HOST")
db_name = os.getenv("DB_NAME")

SQLALCHEMY_DATABASE_URL =  f"postgresql://postgres:{password}@{host}:5432/{db_name}"

engine = create_engine(SQLALCHEMY_DATABASE_URL)

sessionlocal = sessionmaker(expire_on_commit=False,autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = sessionlocal()
    try:
        yield db
    finally:
        db.close()

def create_table():
    Base.metadata.create_all(bind = engine)