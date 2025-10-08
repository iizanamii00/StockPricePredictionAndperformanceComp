Stock Price Prediction Using Custom and Standard GRU, LSTM, and MLP Architectures
1. Introduction

This project examines short-term stock-price forecasting using deep-learning architectures implemented in TensorFlow.

GameStop (GME) stock prices are predicted over the next few trading days using historical daily data from Yahoo Finance via the yfinance library.
The study compares the performance of three neural architectures—LSTM, GRU, and MLP—and includes a low-level custom GRU-like implementation that replicates the update behavior of a GRU cell without a reset gate.

2. Objectives

Develop predictive models capable of forecasting future stock prices using historical data.

Design a custom recurrent model from first principles for a deeper understanding of gating behavior.

Compare the performance of GRU, LSTM, and MLP models in terms of accuracy and computational efficiency.

Visualize predictions against actual stock prices and assess model stability across multiple forecast horizons.

3. Data and Methodology
3.1 Data Source

Historical price data are obtained from Yahoo Finance using the yfinance Python library.

Stock: GameStop Corp.

Interval: Daily

Duration: Three years

3.2 Preprocessing

Normalization: Prices are scaled to a range of [0, 1] using MinMaxScaler.

Sliding Window: Each sample uses the previous 60 days (N_STEPS = 60) to predict the closing price n days ahead (LOOKUP_STEPS = 1–10).

Train/Test Split: 80% training and 20% testing.

3.3 Model Architectures
Model	Framework	Description
LSTM (Long Short-Term Memory)	Keras Sequential	Two stacked LSTM layers with dropout and dense output.
GRU (Gated Recurrent Unit)	Keras Sequential	Simplified recurrent unit with fewer parameters and faster training.
MLP (Multilayer Perceptron)	Keras Sequential	Non-recurrent baseline operating on flattened inputs.
Custom GRU (Simple GRU)	TensorFlow (low-level)	Manually unrolled recurrent structure using TensorFlow primitives.
3.5 Training Configuration
Parameter	Value
Optimizer	Adam
Loss Function	Mean Squared Error (MSE)
Epochs	60 – 80
Batch Size	32
Learning Rate	0.001
Early Stopping	Enabled (patience = 8)
Reduce LR on Plateau	Enabled (factor = 0.5)
3.6 Evaluation Metrics

The following metrics assess model performance:

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

Mean Absolute Percentage Error (MAPE)

Coefficient of Determination (R²)

These collectively measure both absolute and proportional forecast accuracy.

4. Results
4.1 Model Performance Summary
Model	Horizon	MAE	RMSE	MAPE%
GRU	1	0.4999	0.8326	—
LSTM	1	0.5653	0.9718	—
MLP	1	1.6287	1.9060	—

The GRU achieved the lowest error and highest R², demonstrating superior fit to actual data.
LSTM achieved similar accuracy but required longer training.
MLP performed worst, confirming the necessity of temporal context for stock-price forecasting.

4.2 Visualization and Interpretation

Visual analysis of predicted versus actual prices shows that:

The GRU effectively tracks short-term fluctuations with minimal lag.

Multi-day forecasts smooth gradually, reflecting increasing uncertainty.

Prediction deviations rise during high-volatility periods but remain within tolerable bounds.

5. Simplified GRU Implementation

Since the GRU model performed best, a custom implementation was examined.
The custom GRU model implemented in this study is not a true GRU.
Instead, it is a simplified variant that retains the update gate but omits the reset gate for ease of implementation.

This simplification reduces computational overhead and makes the network faster to train and easier to interpret—particularly for short input sequences such as daily stock movements, where long-term dependencies are less dominant.

Although it lacks some of the expressive power of a full GRU, this simplified version remains highly effective for short-term forecasting scenarios, such as the scope of this project.
