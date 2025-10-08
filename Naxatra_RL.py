#!/usr/bin/env python
# coding: utf-8

# In[ ]:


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


# In[1]:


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



# In[2]:


# Using GameStop (GME) as base stock for testing
STOCK = "GME"  
today = dt.date.today()
start = today - dt.timedelta(days=365*3)  # fetch 3 years of data

# Model window configuration

# use 60 past days to predict the next day
N_STEPS = 60       

# forecast up to 10 days ahead
LOOKUP_STEPS = list(range(1, 11))


# In[3]:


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


# In[4]:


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


# In[5]:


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


# In[6]:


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


# In[7]:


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


# In[8]:


# Custom evaluation metrics to copmare model performance against other models
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100


# In[9]:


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


# In[10]:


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


# In[11]:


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


# In[12]:


# Custom Lightweight, self-contained GRU variant Implementation from scratch for interpretability and tighter control
STOCK = "GME"
N_STEPS = 60
LOOKUP_STEPS = [1, 2, 3]  # forecast next 3 days
EPOCHS = 60
BATCH_SIZE = 32
LR = 1e-3
HIDDEN = 128

today = dt.date.today()
start = today - dt.timedelta(days=365 * 3)

class GRUCellSimple(tf.keras.layers.Layer):
    """Minimal GRU cell implemented manually."""
    def __init__(self, input_dim, hidden_dim, name=None):
        super().__init__(name=name)
        self.D, self.H = input_dim, hidden_dim
        glorot = tf.keras.initializers.GlorotUniform()
        self.Wx = tf.Variable(glorot(shape=(self.D, 3*self.H)), trainable=True)
        self.Wh = tf.Variable(glorot(shape=(self.H, 3*self.H)), trainable=True)
        self.b  = tf.Variable(tf.zeros((3*self.H,), dtype=tf.float32), trainable=True)

    def call(self, x_t, h_prev):
        gates = tf.matmul(x_t, self.Wx) + tf.matmul(h_prev, self.Wh) + self.b
        gz, gr, gh = tf.split(gates, 3, axis=-1)
        z = tf.sigmoid(gz)
        r = tf.sigmoid(gr)
        h_tilde = tf.tanh(gh)
        h_t = (1.0 - z) * h_prev + z * h_tilde
        return h_t


class GRURegressorSimple(tf.keras.Model):
    """Unrolls GRUCellSimple over time and maps last hidden state to 1-D output."""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.cell = GRUCellSimple(input_dim, hidden_dim)
        self.head = tf.keras.layers.Dense(1)

    def call(self, X):  # Sequentially apply GRUCellSimple for all time steps
        # X: (B, T, D)
        B = tf.shape(X)[0]
        H = self.cell.H
        h = tf.zeros((B, H), dtype=X.dtype)
        for x_t in tf.unstack(X, axis=1):
            h = self.cell(x_t, h)
        return self.head(h)


df = yfinance.download(STOCK, start=start, end=today, interval='1d', auto_adjust=False, progress=False)
if df.empty:
    raise RuntimeError("No data returned by yfinance.")
df = df.rename(columns={'Close': 'close'})[['close']].copy()
df['date'] = df.index

split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df  = df.iloc[split_idx:].copy()

scaler = MinMaxScaler()
train_df['scaled_close'] = scaler.fit_transform(train_df[['close']])
test_df['scaled_close']  = scaler.transform(test_df[['close']])

plt.style.use('ggplot')
plt.figure(figsize=(14,6))
plt.plot(df['close'], label=f"{STOCK} Close")
plt.title(f"{STOCK} — Last 3 Years")
plt.legend()
plt.show()

def make_xy(dataframe, steps, horizon):
    """Turn a 1D scaled series into (X, y) for GRU training."""
    dfc = dataframe.copy()
    dfc['future'] = dfc['scaled_close'].shift(-horizon)
    dfc.dropna(inplace=True)
    X, y = [], []
    seq = deque(maxlen=steps)
    for val, target in zip(dfc[['scaled_close']].values, dfc['future'].values):
        seq.append(val)
        if len(seq) == steps:
            X.append(np.array(seq))
            y.append([target])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y


# GRU forecasting block

# Reuses existing scaler and data pipeline; trains 3 small GRUs (1,2,3 day horizons)
predictions = []
models = {}

for horizon in LOOKUP_STEPS:
    Xtr, ytr = make_xy(train_df, N_STEPS, horizon)
    Xte, yte = make_xy(test_df, N_STEPS, horizon)

    Xtr = Xtr.astype('float32'); ytr = ytr.astype('float32')
    Xte = Xte.astype('float32'); yte = yte.astype('float32')

    KerasBackend.clear_session()
    model = GRURegressorSimple(input_dim=1, hidden_dim=HIDDEN)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr)).batch(BATCH_SIZE, drop_remainder=True).prefetch(1)
    val_ds   = tf.data.Dataset.from_tensor_slices((Xte, yte)).batch(BATCH_SIZE, drop_remainder=True).prefetch(1)

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=0)
    models[horizon] = model

     # Forecast one step ahead using latest window
    full_scaled = np.concatenate([train_df['scaled_close'].values, test_df['scaled_close'].values]).astype('float32')
    last_window = full_scaled[-N_STEPS:].reshape(1, N_STEPS, 1)
    pred_scaled = model.predict(last_window, verbose=0)
    pred_price  = scaler.inverse_transform(pred_scaled)[0, 0]
    predictions.append(round(float(pred_price), 2))

print(f"{STOCK} prediction for upcoming {len(LOOKUP_STEPS)} days: " +
      ", ".join(f"{p}$" for p in predictions))

Xtr1, ytr1 = make_xy(train_df, N_STEPS, 1)
Xte1, yte1 = make_xy(test_df, N_STEPS, 1)

KerasBackend.clear_session()
model_1d = GRURegressorSimple(input_dim=1, hidden_dim=HIDDEN)
model_1d.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")

train_ds1 = tf.data.Dataset.from_tensor_slices((Xtr1, ytr1)).batch(BATCH_SIZE, drop_remainder=True).prefetch(1)
val_ds1   = tf.data.Dataset.from_tensor_slices((Xte1, yte1)).batch(BATCH_SIZE, drop_remainder=True).prefetch(1)
model_1d.fit(train_ds1, validation_data=val_ds1, epochs=EPOCHS, verbose=0)

yhat_scaled = model_1d.predict(Xte1, verbose=0)
yhat = scaler.inverse_transform(yhat_scaled)[:, 0]

# Plot: custom GRU actual vs predicted
copy_df = df[['close']].copy()
copy_df['predicted_close'] = np.nan
pred_start_idx = split_idx + N_STEPS
end_idx = pred_start_idx + len(yhat)
copy_df.iloc[pred_start_idx:end_idx, copy_df.columns.get_loc('predicted_close')] = yhat

future_dates = [today + dt.timedelta(days=i) for i in range(1, 4)]
for i, d in enumerate(future_dates, start=1):
    ts = pd.Timestamp(d)
    copy_df.loc[ts, 'close'] = np.nan
    copy_df.loc[ts, 'predicted_close'] = predictions[i-1]

plt.style.use('ggplot')
plt.figure(figsize=(16,9))
plt.plot(copy_df['close'].iloc[-150:].head(147), label=f'Actual price for {STOCK}')
plt.plot(copy_df['predicted_close'].iloc[-150:].head(147),
         linestyle='dashed', linewidth=1.2, label=f'Predicted price for {STOCK} (h=1)')
plt.plot(copy_df['predicted_close'].iloc[-150:].tail(3),
         linewidth=2.0, label='Predicted price for future 3 days')
plt.xlabel('Date'); plt.ylabel('Price ($)')
plt.title(f'{STOCK} — Actual vs Predicted (Custom GRU) and Next 3 Days')
plt.legend()
plt.show()

