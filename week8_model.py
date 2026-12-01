# %%
import pandas as pd
import yfinance as yf
import numpy as np

# %%
data = yf.Ticker('AAPL').history(period = '2d')
# df = yf.download('AAPL',period = '5d', progress=False)

# %%
# histoy = []

# for index, rows in data.iterrows():
#     histoy.append({'date':index.date(),
#                    'Open':round(rows['Open'],2)
#                    ,'High':round(rows['High'],2)
#                    ,'Low':round(rows['Low'],2)
#                    ,'Close':rows['Close']
#                    ,'Volume':int(rows['Volume'])})

# r = {'ticker':'AAPL', 'History':histoy}
# print(r)

# %%
ticker = 'AAPL'
df = yf.download(ticker,start='2015-01-01', end='2025-01-01', progress=False)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

df['ma7'] = df["Close"].rolling(window=7).mean()
df['ma21'] = df["Close"].rolling(window=21).mean()

df['close_vs_ma7'] = df['Close'] / (df['ma7'])
df['close_vs_ma21'] = df['Close'] / (df['ma21'])

df['ma7_vs_ma21'] = df['ma7'] / (df['ma21'])

# %%
delta = df['Close'].diff()
gain = delta.clip(lower= 0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
rs = avg_gain / avg_loss
df["rsi"] = 100 - (100 / (1 + rs))

# %%
df["volume_change"] = df["Volume"].pct_change()
df['volume_change'] = df['volume_change'].replace([np.inf, -np.inf], np.nan)


FEATURES = ["close_vs_ma7", "close_vs_ma21", "ma7_vs_ma21", "rsi", "volume_change"]
df = df.dropna(subset=FEATURES + ["ma7", "ma21"])


# %%
df['Close_5d_future'] = df['Close'].shift(-5)

# %%

df['future_return'] = df['Close_5d_future'] /  df['Close'] -1
df = df.dropna(subset=['future_return'])

# %%
condition = [
    df['future_return']> 0.01,
    df['future_return']< -0.01
]
choices = ['Buy','Sell' ]
df['label'] = np.select(condition,choices, 'Hold')


splitcondtion = [
    df['label'] == 'Sell',
    df['label'] =='Hold',
    df['label'] == 'Buy'

]

splitchoices = [0,1,2]

# %%
df['label_id'] = np.select(splitcondtion, splitchoices)

# %%
Training_df = df.iloc[:int(len(df)*0.8)]
Testting_df = df.iloc[int(len(df)*0.8)+5:] 

# %%
X_train = Training_df[FEATURES]
y_train = Training_df["label_id"]
X_test =   Testting_df[FEATURES]
y_test = Testting_df["label_id"]

# %%
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)   


# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
random_state=42

# %%
logic = LogisticRegression(max_iter=1000)
logic.fit(X_train,y_train)

# %%
y_pred = logic.predict(X_test)
x_pred = logic.predict(X_train)

# %%
train_pred = accuracy_score(y_train,x_pred)

# %%
accuracy = accuracy_score(y_test,y_pred)
cm = confusion_matrix(y_test,y_pred)
class_report = classification_report(y_test,y_pred)


# %%
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np

# %%
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# %%
X_train_t = torch.tensor(X_train,dtype=torch.float32).to(device)
X_test_t = torch.tensor(X_test,dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train.values,dtype=torch.long).to(device)
y_test_t = torch.tensor(y_test.values,dtype=torch.long).to(device)

# %%
# y_train_t = y_train_t.view(y_train_t.shape[0], 1)
# y_test_t = y_test_t.view(y_test_t.shape[0], 1)

# %%
X_test_t.dtype

# %%
inputFeatures = len(FEATURES)
hidden1,hidden2, output = 32,16,3
epocs = 1000
learning_rate = 0.0001

# %%
class NewModel(nn.Module):
    def __init__(self,inputFeatures, hidden1, hidden2, output):
        super(NewModel, self).__init__()
        self.L1 = nn.Linear(inputFeatures,hidden1)
        self.relu = nn.ReLU()
        self.L2 = nn.Linear(hidden1, hidden2)
        self.L3 = nn.Linear(hidden2, output)

    def forward(self,x):
        out = self.L1(x)
        out = self.relu(out)
        out = self.L2(out)
        out = self.relu(out)
        out = self.L3(out)
        # out = torch.sigmoid(out)

        return out

# %%
model = NewModel(inputFeatures, hidden1, hidden2, output).to(device)

# %%
# Add class weights to loss function
weights = torch.tensor([1.0, 1.5, 1.0]).to(device)  # boost Hold class
criteria = nn.CrossEntropyLoss(weight=weights)
criteria = nn.CrossEntropyLoss(weight=weights).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)

# %%
for epoc in range(epocs):
    # X_train_t = X_train_t.to(device)
    # y_train_t = y_train_t.to(device)

    y_pred = model(X_train_t)

    Loss = criteria(y_pred,y_train_t)
    optimizer.zero_grad()
    Loss.backward()

    optimizer.step()

    if (epoc + 1) % 100 == 0:
        print(f'epoc: {epoc}, Loss = {Loss.item():.4}')
    

# %%
with torch.no_grad():
    trainPred = model(X_train_t).argmax(dim=1)
    testPred = model(X_test_t).argmax(dim=1)
    trainacc = (trainPred == y_train_t).float().mean().item()
    testacc = (testPred == y_test_t).float().mean().item()

# %%
print(f"\nTrain accuracy: {trainacc:.4f}")
print(f"Test accuracy:  {testacc:.4f}")
print("(Baselines: logistic regression 0.4413, always Buy 0.482)")

y_true = y_test_t.cpu().numpy()
y_hat = testPred.cpu().numpy()

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_hat))
print("\nClassification Report:")
print(classification_report(y_true, y_hat))

# %%
import os
import json
import joblib

os.makedirs("artifacts", exist_ok=True)

# 1. Model weights
torch.save(model.state_dict(), "artifacts/model.pt")

# 2. Fitted scaler
joblib.dump(sc, "artifacts/scaler.joblib")

# 3. Architecture, feature order, label mapping
config = {
    "input_features": inputFeatures,
    "hidden1": hidden1,
    "hidden2": hidden2,
    "output": output,
    "features": list(FEATURES),
    "labels": {"0": "Sell", "1": "Hold", "2": "Buy"},
    "ticker_trained_on": "AAPL",
    "label_horizon_days": 5,
    "label_threshold": 0.01,
}
with open("artifacts/config.json", "w") as f:
    json.dump(config, f, indent=2)

# --- Reload test: must reproduce the same test accuracy ---
with open("artifacts/config.json") as f:
    cfg = json.load(f)

loaded = NewModel(cfg["input_features"], cfg["hidden1"], cfg["hidden2"], cfg["output"]).to(device)
loaded.load_state_dict(torch.load("artifacts/model.pt", map_location=device))
loaded.eval()

with torch.no_grad():
    pred = loaded(X_test_t).argmax(dim=1)

print("Reloaded test accuracy:", (pred == y_test_t).float().mean().item())

# %%
torch.save(model.state_dict(), 'stocksignal_model.pth')

# %%
model = NewModel(5, 32, 16, 3)
model.load_state_dict(torch.load('stocksignal_model.pth', map_location='cpu', weights_only=True))
model.eval()
print(model(torch.zeros(1, 5)).shape)  # expect: torch.Size([1, 3])

# %%
ckpt = torch.load('stocksignal_model.pth', map_location='cpu', weights_only=True)
print(ckpt.keys())


