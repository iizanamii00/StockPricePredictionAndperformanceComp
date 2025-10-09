#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ***************************************************************
#  Stock Price Prediction using GRU, LSTM, and MLP Architectures
#  Dependencies Installation:
#  Run the following command before executing this script:
#
#      pip install numpy pandas matplotlib yfinance scikit-learn tensorflow
#
#  This script requires TensorFlow (which includes Keras),
#  along with supporting libraries for data handling, scaling,
#  visualization, and stock data retrieval.
# ***************************************************************


# In[2]:


# Core libs and utilities for data handling, ML, and plotting
import numpy as np
import datetime as dt
import tensorflow as tf
from tensorflow.keras import backend as KerasBackend
from collections import deque
from datetime import timedelta

import matplotlib.pyplot as plt
import yfinance as yfinance
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Keras modules for building sequential neural models
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Omports for Evaluation metrics
from keras.layers import GRU, Flatten, Input
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



# In[3]:


# Using GameStop (GME) as base stock for testing
STOCK = "GME"  
today = dt.date.today()
start = today - dt.timedelta(days=365*3)  # fetch 3 years of data

# Model window configuration

# use 60 past days to predict the next day
N_STEPS = 60       

# forecast up to 10 days ahead
LOOKUP_STEPS = list(range(1, 11))


# In[4]:


# Download daily GME data
df = yfinance.download(STOCK, start=start, end=today, interval='1d', auto_adjust=False, progress=False)

# Rename to standard column and add date index
df = df.rename(columns={'Close': 'close'}).copy()
df['date'] = df.index

# Split dataset (80/20)
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df  = df.iloc[split_idx:].copy()

# Normalize using MinMaxScaler (fit only on training)
scaler = MinMaxScaler()
train_df['scaled_close'] = scaler.fit_transform(train_df[['close']])
test_df['scaled_close']  = scaler.transform(test_df[['close']])

# Quick sanity plot of price history
plt.style.use('ggplot')
plt.figure(figsize=(14,6))
plt.plot(df['close'], label=f"{STOCK} Closing Prices")
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.title(f"{STOCK} - Daily Close Prices (Past 3 Years)")
plt.legend()
plt.show()


# In[5]:


# Build I/O sequences 
def make_xy(data, steps, horizon):
    data = data.copy()
    data['future'] = data['scaled_close'].shift(-horizon)
    data.dropna(inplace=True)
    
    X, y = [], []
    seq = deque(maxlen=steps)
    for val, target in zip(data[['scaled_close']].values, data['future'].values):
        seq.append(val)
        if len(seq) == steps:
            X.append(np.array(seq))
            y.append(target)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# Build the LSTM model
def build_model():
    m = Sequential([
        LSTM(60, return_sequences=True, input_shape=(N_STEPS, 1)),
        Dropout(0.3),
        LSTM(120, return_sequences=False),
        Dropout(0.3),
        Dense(20, activation='relu'),
        Dense(1)
    ])
    m.compile(optimizer='adam', loss='mse')
    return m


# In[6]:


# Data prep for forcasting 
predictions = []

for horizon in LOOKUP_STEPS:
    Xtr, ytr = make_xy(train_df, N_STEPS, horizon)
    Xte, yte = make_xy(test_df, N_STEPS, horizon)
    
    model = build_model()
    model.fit(
        Xtr, ytr,
        epochs=80,
        batch_size=8,
        verbose=0,
        validation_data=(Xte, yte),
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4)
        ]
    )
    
    # Predict next value using last observed window
    full_scaled = np.concatenate([train_df['scaled_close'], test_df['scaled_close']])
    last_window = full_scaled[-N_STEPS:].reshape(1, N_STEPS, 1).astype(np.float32)
    pred_scaled = model.predict(last_window, verbose=0)
    pred_price = scaler.inverse_transform(pred_scaled)[0, 0]
    predictions.append(round(float(pred_price), 2))

#Print results before plot
print(f"{STOCK} predicted prices for the next {len(LOOKUP_STEPS)} days:")
for i, p in enumerate(predictions, 1):
    print(f"Day {i}: ${p}")


# In[7]:


# Visual check (1-day horizon)
h = 1
Xtr, ytr = make_xy(train_df, N_STEPS, h)
Xte, yte = make_xy(test_df, N_STEPS, h)

model = build_model()
model.fit(
    Xtr, ytr,
    epochs=80,
    batch_size=8,
    verbose=0,
    validation_data=(Xte, yte),
    callbacks=[EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)]
)

# Prediction vs actual
yhat_scaled = model.predict(Xte, verbose=0)
yhat = scaler.inverse_transform(yhat_scaled)

# Align predictions with time on x-axis
pred_start_idx = split_idx + N_STEPS
aligned = df[['close']].copy()
aligned['predicted_close'] = np.nan
aligned.iloc[pred_start_idx:pred_start_idx+len(yhat), aligned.columns.get_loc('predicted_close')] = yhat[:, 0]

#Plot overlapping graph for visualising accuracy
plt.style.use('ggplot')
plt.figure(figsize=(16, 8))
plt.plot(aligned['close'].tail(300), label='Actual', linewidth=2)
plt.plot(aligned['predicted_close'].tail(300), linestyle='dashed', linewidth=1.5, label='Predicted (1-day ahead)')
plt.xlabel("Date")
plt.ylabel("Price ($)")
plt.title(f"{STOCK} - Actual vs Predicted Closing Price")
plt.legend()
plt.show()


# In[8]:


# Future-day forecast table
if predictions:
    forecast_dates = [today + timedelta(days=i) for i in range(1, len(predictions)+1)]
    forecast_df = pd.DataFrame({
        "Date": [d.strftime("%Y-%m-%d") for d in forecast_dates],
        "Predicted Close ($)": predictions
    })
    display(forecast_df)
else:
    print(" No predictions available. Run the previous cell first.")


# In[9]:


# Custom evaluation metrics to copmare model performance against other models
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100


# In[10]:


# Define multiple model architectures: LSTM vs GRU vs MLP

def build_lstm_model():
    m = Sequential([
        LSTM(60, return_sequences=True, input_shape=(N_STEPS, 1)),
        Dropout(0.3),
        LSTM(120, return_sequences=False),
        Dropout(0.3),
        Dense(20, activation='relu'),
        Dense(1)
    ])
    m.compile(optimizer='adam', loss='mse')
    return m

def build_gru_model():
    m = Sequential([
        GRU(80, return_sequences=True, input_shape=(N_STEPS, 1)),
        Dropout(0.3),
        GRU(120, return_sequences=False),
        Dropout(0.3),
        Dense(20, activation='relu'),
        Dense(1)
    ])
    m.compile(optimizer='adam', loss='mse')
    return m

def build_mlp_model():
    # flatten the (N_STEPS, 1) sequence to a vector of length N_STEPS
    m = Sequential([
        Input(shape=(N_STEPS, 1)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1)
    ])
    m.compile(optimizer='adam', loss='mse')
    return m


# In[11]:


#Training & evaluation loop for each architecture
def train_and_eval(model_builder, name, horizon=1, epochs=80, batch_size=8):
    #Data Prep
    Xtr, ytr = make_xy(train_df, N_STEPS, horizon)
    Xte, yte = make_xy(test_df,  N_STEPS, horizon)

    # Set model to be tested this instance
    model = model_builder()
    
    # MLP expects flat input; LSTM/GRU use (steps,1)
    def adapt_inp(X):
        if name.lower() == "mlp":
            return X.reshape(X.shape[0], N_STEPS, 1)[:, :, 0]  # -> (samples, N_STEPS)
        return X  # keep (samples, N_STEPS, 1)
    
    Xtr_ad = adapt_inp(Xtr)
    Xte_ad = adapt_inp(Xte)

    # fit function
    model.fit(
        Xtr_ad, ytr,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        validation_data=(Xte_ad, yte),
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=0)
        ]
    )

    # Predict 
    yhat_scaled = model.predict(Xte_ad, verbose=0)

    # Impose Actual
    y_true = scaler.inverse_transform(yte.reshape(-1, 1)).reshape(-1)
    y_pred = scaler.inverse_transform(yhat_scaled.reshape(-1, 1)).reshape(-1)

    # Metrics Eval
    metrics = {
        "model": name,
        "horizon": horizon,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE%": mape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

    # Aligned prediction series (for plotting)
    pred_start_idx = split_idx + N_STEPS  # where test predictions start
    aligned_idx = df.index[pred_start_idx:pred_start_idx+len(y_pred)]
    aligned_true = pd.Series(y_true, index=aligned_idx, name="Actual")
    aligned_pred = pd.Series(y_pred, index=aligned_idx, name=f"{name} pred")

    return metrics, aligned_true, aligned_pred


# In[12]:


# Compare LSTM, GRU, and MLP on same horizon

HORIZON = 1  # compare all three on 1-day ahead
results = []
series_for_plot = []

for name, builder in [
    ("LSTM", build_lstm_model),
    ("GRU",  build_gru_model),
    ("MLP",  build_mlp_model),
]:
    m, y_true_aligned, y_pred_aligned = train_and_eval(builder, name, horizon=HORIZON)
    results.append(m)
    series_for_plot.append((name, y_true_aligned, y_pred_aligned))

# Results summary
metrics_df = pd.DataFrame(results).sort_values(["horizon", "RMSE"]).reset_index(drop=True)
display(metrics_df)

# Overlapping Plot 
plt.style.use('ggplot')
plt.figure(figsize=(16, 8))

# plot actuals
plt.plot(series_for_plot[0][1].tail(300), label="Actual", linewidth=2)

for name, _, ypred in series_for_plot:
    plt.plot(ypred.tail(300), linestyle='dashed', linewidth=1.5, label=f"{name} (h={HORIZON})")

plt.title(f"{STOCK} — Actual vs Predicted (Test set, horizon={HORIZON})")
plt.xlabel("Date"); plt.ylabel("Price ($)")
plt.legend()
plt.show()


# In[13]:


# Custom GRU built with NumPy to predict stock prices.

# Reproducibility
rng = np.random.default_rng(42)

# Config
STOCK = "GME"
N_STEPS = 60                 # lookback window
LOOKUP_STEPS = [1, 2, 3]     # forecast horizons
EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8  # Adam
HIDDEN = 128

today = dt.date.today()
start = today - dt.timedelta(days=365*3)

# Load data
df = yfinance.download(STOCK, start=start, end=today, interval='1d', auto_adjust=False, progress=False)
if df.empty:
    raise RuntimeError("No data returned by yfinance. Check symbol/range/network.")
df = df.rename(columns={"Close": "close"})[['close']].copy()
df['date'] = df.index

# Train/test split
split_idx = int(len(df)*0.8)
train_df = df.iloc[:split_idx].copy()
test_df  = df.iloc[split_idx:].copy()

# Scale (fit on train only)
scaler = MinMaxScaler()
train_df['scaled_close'] = scaler.fit_transform(train_df[['close']])
test_df['scaled_close']  = scaler.transform(test_df[['close']])

def make_xy(frame, steps, horizon):
    """Create X:(N, steps, 1), y:(N,1) for given horizon from a 1D scaled series."""
    s = frame['scaled_close'].values.astype(np.float32)
    future = np.roll(s, -horizon)
    N = len(s) - steps - horizon + 1
    X = np.stack([s[i:i+steps] for i in range(N)], axis=0)[..., None]  # (N, steps, 1)
    y = future[steps-1:steps-1+N].reshape(-1,1)                         # (N,1)
    return X, y

# Quick sanity plot
plt.figure(figsize=(12,4))
plt.plot(df['close'])
plt.title(f"{STOCK} — 3y daily close")
plt.xlabel("Date"); plt.ylabel("Price ($)")
plt.show()

def sigmoid(x):
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    expx = np.exp(x[neg])
    out[neg] = expx / (1.0 + expx)
    return out

def dsigmoid(y):  # y = sigmoid(x)
    return y * (1.0 - y)

def dtanh(y):     # y = tanh(x)
    return 1.0 - y*y

class GRU_Numpy:
    """
    A minimal trainable GRU (NumPy-only) for regression:
      - True GRU: reset gate applied inside candidate
      - Single output y = h_T @ Wo + bo
      - MSE loss, Adam optimizer
    Shapes:
      X: (B, T, D), y: (B, 1), h: (B, H)
    """
    def __init__(self, input_dim, hidden_dim, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, rng=None):
        self.D, self.H = input_dim, hidden_dim
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.rng = rng if rng is not None else np.random.default_rng()

        def glorot(n_in, n_out):
            lim = np.sqrt(6.0/(n_in+n_out))
            return self.rng.uniform(-lim, lim, size=(n_in, n_out)).astype(np.float32)

        # GRU parameters
        self.Wz = glorot(self.D, self.H); self.Uz = glorot(self.H, self.H); self.bz = np.zeros((self.H,), np.float32)
        self.Wr = glorot(self.D, self.H); self.Ur = glorot(self.H, self.H); self.br = np.zeros((self.H,), np.float32)
        self.Wh = glorot(self.D, self.H); self.Uh = glorot(self.H, self.H); self.bh = np.zeros((self.H,), np.float32)

        # Output head
        self.Wo = glorot(self.H, 1);      self.bo = np.zeros((1,), np.float32)

        # Adam moment buffers
        self._init_moments()

    def _init_moments(self):
        self.m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.t = 0

    def params(self):
        return {
            "Wz": self.Wz, "Uz": self.Uz, "bz": self.bz,
            "Wr": self.Wr, "Ur": self.Ur, "br": self.br,
            "Wh": self.Wh, "Uh": self.Uh, "bh": self.bh,
            "Wo": self.Wo, "bo": self.bo
        }

    # forward pass store & cache for BPTT
    def forward(self, X):
        B, T, D = X.shape
        H = self.H
        h = np.zeros((B, H), dtype=np.float32)
        self.cache = {"x": [], "hprev": [], "z": [], "r": [], "h_tilde": [], "h": []}

        for t in range(T):
            xt = X[:, t, :]             # (B, D)
            self.cache["x"].append(xt)
            self.cache["hprev"].append(h.copy())

            z = sigmoid(xt @ self.Wz + h @ self.Uz + self.bz)                           # (B, H)
            r = sigmoid(xt @ self.Wr + h @ self.Ur + self.br)                           # (B, H)
            a = xt @ self.Wh + (r * h) @ self.Uh + self.bh                              # (B, H)
            h_tilde = np.tanh(a)                                                        # (B, H)
            h = (1.0 - z) * h + z * h_tilde                                             # (B, H)

            self.cache["z"].append(z); self.cache["r"].append(r)
            self.cache["h_tilde"].append(h_tilde); self.cache["h"].append(h.copy())

        yhat = h @ self.Wo + self.bo                                                    # (B, 1)
        self.cache["h_last"] = h
        return yhat

    #  backward pass BPTT
    def backward(self, yhat, ytrue):
        # dLoss/dyhat for MSE (mean per batch)
        B = yhat.shape[0]
        dy = (yhat - ytrue) / B  # (B,1)

        # Grad containers
        grads = {k: np.zeros_like(v) for k, v in self.params().items()}

        # Output layer grads
        h_T = self.cache["h_last"]        # (B,H)
        grads["Wo"] += h_T.T @ dy         # (H,1)
        grads["bo"] += dy.sum(axis=0)     # (1,)

        # Backprop into h_T
        dh = dy @ self.Wo.T               # (B,H)

        # Through time
        for t in reversed(range(len(self.cache["h"]))):
            z = self.cache["z"][t]            # (B,H)
            r = self.cache["r"][t]            # (B,H)
            h_tilde = self.cache["h_tilde"][t]
            h_prev = self.cache["hprev"][t]
            xt = self.cache["x"][t]

            # h_t = (1-z)*h_prev + z*h_tilde
            dh_t = dh.copy()  # gradient w.r.t h_t

            # contributions
            dhtilde = dh_t * z                                    # (B,H)
            dz = dh_t * (h_tilde - h_prev)                        # (B,H)
            dh = dh_t * (1.0 - z)                                 # start dh for previous timestep

            # h_tilde = tanh(a); a = xt Wh + (r*h_prev) Uh + bh
            da = dhtilde * dtanh(h_tilde)                         # (B,H)
            grads["Wh"] += xt.T @ da                               # (D,H)
            grads["Uh"] += (r * h_prev).T @ da                     # (H,H)
            grads["bh"] += da.sum(axis=0)

            # split d(r*h_prev) term
            drh = da @ self.Uh.T                                   # (B,H)
            dr = drh * h_prev                                      # (B,H)
            dh += drh * r                                          # add path to dh_prev

            # r = sigmoid(...)
            db_r = dr * dsigmoid(r)                                # (B,H)
            grads["Wr"] += xt.T @ db_r
            grads["Ur"] += h_prev.T @ db_r
            grads["br"] += db_r.sum(axis=0)
            # add paths to inputs of r
            dh += db_r @ self.Ur.T

            # z = sigmoid(...)
            db_z = dz * dsigmoid(z)                                # (B,H)
            grads["Wz"] += xt.T @ db_z
            grads["Uz"] += h_prev.T @ db_z
            grads["bz"] += db_z.sum(axis=0)
            dh += db_z @ self.Uz.T

        return grads

    # Adam update
    def step_adam(self, grads):
        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)
        for name, param in self.params().items():
            g = grads[name]
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * (g * g)
            mhat = self.m[name] / (1 - self.beta1**self.t)
            vhat = self.v[name] / (1 - self.beta2**self.t)
            param -= lr_t * mhat / (np.sqrt(vhat) + self.eps)
            
def iterate_minibatches(X, y, batch_size, shuffle=True, rng=None):
    N = X.shape[0]
    idx = np.arange(N)
    if shuffle:
        (rng or np.random).shuffle(idx)
    for i in range(0, N, batch_size):
        j = idx[i:i+batch_size]
        if len(j) < batch_size:
            continue
        yield X[j], y[j]

def train_epoch(model, X, y, batch_size, rng=None):
    losses = []
    for xb, yb in iterate_minibatches(X, y, batch_size, shuffle=True, rng=rng):
        yhat = model.forward(xb)
        loss = np.mean((yhat - yb)**2)
        grads = model.backward(yhat, yb)
        model.step_adam(grads)
        losses.append(loss)
    return float(np.mean(losses)) if losses else np.nan

def evaluate(model, X, y, batch_size):
    losses = []
    for xb, yb in iterate_minibatches(X, y, batch_size, shuffle=False):
        yhat = model.forward(xb)
        loss = np.mean((yhat - yb)**2)
        losses.append(loss)
    return float(np.mean(losses)) if losses else np.nan


predictions = []
models = {}

# Iterate over all forecast horizons (e.g. 1, 2, 3 days ahead)
for horizon in LOOKUP_STEPS:
    # Build dataset for the current forecast horizon
    Xtr, ytr = make_xy(train_df, N_STEPS, horizon)
    Xte, yte = make_xy(test_df,  N_STEPS, horizon)

    # Initialize the GRU model
    model = GRU_Numpy(input_dim=1, hidden_dim=HIDDEN, lr=LR, beta1=BETA1, beta2=BETA2, eps=EPS, rng=rng)

    # Train model for configured epochs
    for ep in range(1, EPOCHS+1):
        tr_loss = train_epoch(model, Xtr, ytr, BATCH_SIZE, rng=rng)
        if ep % 10 == 0 or ep == 1 or ep == EPOCHS:
            te_loss = evaluate(model, Xte, yte, BATCH_SIZE)

    models[horizon] = model

    # Predict the next day's price using the most recent available data window
    full_scaled = np.concatenate([train_df['scaled_close'].values, test_df['scaled_close'].values]).astype(np.float32)
    last_window = full_scaled[-N_STEPS:].reshape(1, N_STEPS, 1)
    pred_scaled = model.forward(last_window)
    pred_price  = scaler.inverse_transform(pred_scaled.reshape(-1,1))[0,0]
    predictions.append(round(float(pred_price), 2))

# Display predicted prices for the defined forecast window
print(f"\n{STOCK} prediction for the next {len(LOOKUP_STEPS)} days: " + ", ".join(f"{p}$" for p in predictions))

# Re-train a fresh GRU instance for 1-day ahead forecast to align with test data for visual comparison
h = 1
Xtr1, ytr1 = make_xy(train_df, N_STEPS, h)
Xte1, yte1 = make_xy(test_df,  N_STEPS, h)
model_1d = GRU_Numpy(input_dim=1, hidden_dim=HIDDEN, lr=LR, beta1=BETA1, beta2=BETA2, eps=EPS, rng=rng)

for ep in range(1, EPOCHS+1):
    _ = train_epoch(model_1d, Xtr1, ytr1, BATCH_SIZE, rng=rng)

# Generate test predictions in batches for plotting
yhat_scaled = []
for i in range(0, Xte1.shape[0], BATCH_SIZE):
    xb = Xte1[i:i+BATCH_SIZE]
    if xb.shape[0] == BATCH_SIZE:
        yhat_scaled.append(model_1d.forward(xb))
    else:
        # Pad incomplete final batch for consistent shape
        pad = BATCH_SIZE - xb.shape[0]
        xb_pad = np.concatenate([xb, np.repeat(xb[-1:], pad, axis=0)], axis=0)
        yhat_scaled.append(model_1d.forward(xb_pad)[:xb.shape[0]])
yhat_scaled = np.vstack(yhat_scaled)

# Convert scaled predictions back to original price range
yhat = scaler.inverse_transform(yhat_scaled)[:,0]

# Align predictions with dates for visualization
copy_df = df[['close']].copy()
copy_df['predicted_close'] = np.nan
pred_start_idx = split_idx + N_STEPS
end_idx = pred_start_idx + len(yhat)
copy_df.iloc[pred_start_idx:end_idx, copy_df.columns.get_loc('predicted_close')] = yhat

# Add future-day predictions from the multi-horizon run
future_dates = [today + dt.timedelta(days=i) for i in range(1, 4)]
for i, d in enumerate(future_dates, start=1):
    ts = pd.Timestamp(d)
    copy_df.loc[ts, 'close'] = np.nan
    copy_df.loc[ts, 'predicted_close'] = predictions[i-1]

# Visualize actual vs predicted stock prices
plt.figure(figsize=(16,9))
plt.plot(copy_df['close'].iloc[-150:].head(147), label=f'Actual price for {STOCK}')
plt.plot(copy_df['predicted_close'].iloc[-150:].head(147),
         linestyle='dashed', linewidth=1.2, label=f'Predicted price for {STOCK} (h=1)')
plt.plot(copy_df['predicted_close'].iloc[-150:].tail(3),
         linewidth=2.0, label='Predicted price for future 3 days')
plt.xlabel('Date'); plt.ylabel('Price ($)')
plt.title(f'{STOCK} — Actual vs Predicted (NumPy GRU) and Next 3 Days')
plt.legend()
plt.show()


# In[14]:


# Keras GRU vs NumPy GRU Perf Comparision


# Fallback in case build_gru_model isn't in scope
if 'build_gru_model' not in globals():
    def build_gru_model():
        m = Sequential([
            GRU(80, return_sequences=True, input_shape=(N_STEPS, 1)),
            Dropout(0.3),
            GRU(120, return_sequences=False),
            Dropout(0.3),
            Dense(20, activation='relu'),
            Dense(1)
        ])
        m.compile(optimizer='adam', loss='mse')
        return m

# Train Keras GRU on the same for parity pursposes
keras_gru = build_gru_model()
keras_gru.fit(
    Xtr1, ytr1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=0,
    validation_data=(Xte1, yte1)
)

# Predict on test windows and inverse-scale to dollars
yhat_scaled_keras = keras_gru.predict(Xte1, verbose=0)
yhat_keras = scaler.inverse_transform(yhat_scaled_keras.reshape(-1, 1)).ravel()

# Align both series to the same date index window
pred_start_idx = split_idx + N_STEPS
n_common = min(len(yhat), len(yhat_keras))
aligned_idx = df.index[pred_start_idx:pred_start_idx + n_common]

actual_series = pd.Series(
    scaler.inverse_transform(yte1.reshape(-1,1)).ravel()[:n_common],
    index=aligned_idx, name="Actual"
)
numpy_gru_series = pd.Series(yhat[:n_common], index=aligned_idx, name="NumPy GRU (h=1)")
keras_gru_series = pd.Series(yhat_keras[:n_common], index=aligned_idx, name="Keras GRU (h=1)")

# Quick metrics
def _rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
print("== Test Metrics (h=1) ==")
print(f"NumPy GRU  - MAE: {mean_absolute_error(actual_series, numpy_gru_series):.4f}  "
      f"RMSE: {_rmse(actual_series, numpy_gru_series):.4f}  "
      f"R²: {r2_score(actual_series, numpy_gru_series):.4f}")
print(f"Keras GRU  - MAE: {mean_absolute_error(actual_series, keras_gru_series):.4f}  "
      f"RMSE: {_rmse(actual_series, keras_gru_series):.4f}  "
      f"R²: {r2_score(actual_series, keras_gru_series):.4f}")

# Overlay plot: Actual vs NumPy GRU vs Keras GRU (last ~300 points)
plt.style.use('ggplot')
plt.figure(figsize=(16, 8))
plt.plot(actual_series.tail(300), label="Actual", linewidth=2)
plt.plot(numpy_gru_series.tail(300), linestyle='--', linewidth=1.6, label="NumPy GRU (h=1)")
plt.plot(keras_gru_series.tail(300), linestyle=':', linewidth=1.8, label="Keras GRU (h=1)")
plt.title(f"{STOCK} — Actual vs NumPy GRU vs Keras GRU (Test set, h=1)")
plt.xlabel("Date"); plt.ylabel("Price ($)")
plt.legend()
plt.show()


# In[ ]:




