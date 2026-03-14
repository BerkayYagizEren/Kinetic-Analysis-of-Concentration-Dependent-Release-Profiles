import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# 1. Load Data
df = pd.read_csv('salim_verileri.csv')

# 2. Data Preparation (Scaling)
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[['Time', 'Concentration', 'Q']])
df_scaled = pd.DataFrame(scaled_data, columns=['Time', 'Concentration', 'Q'])


# 3. Windowing for LSTM (Look-back)
def create_sequences(data_scaled, window_size=3):
    X, y = [], []
    concs = np.unique(data_scaled[:, 1])
    for c in concs:
        group_data = data_scaled[data_scaled[:, 1] == c]
        for i in range(len(group_data) - window_size):
            X.append(group_data[i:i + window_size])
            y.append(group_data[i + window_size, 2])
    return np.array(X), np.array(y)


window_size = 3
X, y = create_sequences(df_scaled.values, window_size)

# 4. LSTM Model Architecture
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
    Dropout(0.2),
    LSTM(20, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=200, batch_size=4, verbose=0)

# 5. Obtaining Predictions and Inverse Scaling
all_predictions_scaled = model.predict(X)
results = []
idx = 0
concs = df['Concentration'].unique()

for c in concs:
    group = df[df['Concentration'] == c].reset_index(drop=True)
    for i in range(len(group) - window_size):
        time_val = group.iloc[i + window_size]['Time']
        actual_q = group.iloc[i + window_size]['Q']
        pred_scaled = all_predictions_scaled[idx][0]

        # Inverse transform Q value to original unit (mg/g)
        dummy = np.zeros((1, 3))
        dummy[0, 2] = pred_scaled
        pred_q = scaler.inverse_transform(dummy)[0, 2]

        results.append({
            'Time (min)': time_val,
            'Concentration (mg/mL)': c,
            'Actual_Q (mg/g)': actual_q,
            'Predicted_Q (mg/g)': pred_q,
            'Error (Q)': abs(actual_q - pred_q)
        })
        idx += 1

# 6. Save Numerical Results as CSV
results_df = pd.DataFrame(results)
results_df.to_csv('lstm_prediction_results.csv', index=False)

# 7. Sample Visualization (Example for 1 mg/mL group)
subset = results_df[results_df['Concentration (mg/mL)'] == 1.0]
plt.plot(subset['Time (min)'], subset['Actual_Q (mg/g)'], 'bo-', label='Actual Data')
plt.plot(subset['Time (min)'], subset['Predicted_Q (mg/g)'], 'r*--', label='LSTM Prediction')
plt.xlabel('Time (min)')
plt.ylabel('Cumulative Release (mg/g)')
plt.title('LSTM Release Prediction (1 mg/mL)')
plt.legend()
plt.savefig('lstm_prediction_plot.png')