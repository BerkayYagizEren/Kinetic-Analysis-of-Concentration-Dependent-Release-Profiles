import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout

# 1. Load Data
df = pd.read_csv('salim_verileri.csv')

# 2. Data Preparation (Scaling)
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[['Time', 'Concentration', 'Q']])
df_scaled = pd.DataFrame(scaled_data, columns=['Time', 'Concentration', 'Q'])


# 3. Windowing Function (Past 3 steps)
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

# 4. Create GRU Model (Simpler architecture than LSTM)
model_gru = Sequential([
    GRU(50, activation='relu', input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
    Dropout(0.2),
    GRU(20, activation='relu'),
    Dense(1)
])
model_gru.compile(optimizer='adam', loss='mse')

# 5. Train the Model
model_gru.fit(X, y, epochs=200, batch_size=4, verbose=0)

# 6. Predict and Save Results
all_predictions_scaled = model_gru.predict(X)
results = []
idx = 0
concs = df['Concentration'].unique()

for c in concs:
    group = df[df['Concentration'] == c].reset_index(drop=True)
    for i in range(len(group) - window_size):
        time_val = group.iloc[i + window_size]['Time']
        actual_q = group.iloc[i + window_size]['Q']
        pred_scaled = all_predictions_scaled[idx][0]

        # Inverse transform values back to original unit (mg/g)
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

# 7. Save Numerical Output
results_df = pd.DataFrame(results)
results_df.to_csv('gru_prediction_results.csv', index=False)

# 8. Visualization (Example for 1 mg/mL group)
subset = results_df[results_df['Concentration (mg/mL)'] == 1.0]
plt.plot(subset['Time (min)'], subset['Actual_Q (mg/g)'], 'bo-', label='Actual Data')
plt.plot(subset['Time (min)'], subset['Predicted_Q (mg/g)'], 'g^--', label='GRU Prediction')
plt.title('GRU Release Prediction (1 mg/mL)')
plt.legend()
plt.savefig('GRU_prediction_plot.png')