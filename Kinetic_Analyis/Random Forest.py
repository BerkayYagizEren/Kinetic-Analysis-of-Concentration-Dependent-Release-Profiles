import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# 1. Load Data
df = pd.read_csv('salim_verileri.csv')

# 2. Features (Inputs) and Target Variable
X = df[['Time', 'Concentration']]
y = df['Q']

# 3. Create Random Forest Model
# Uses 100 different decision trees to produce the most stable result
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# 4. Train the Model
rf_model.fit(X, y)

# 5. Obtain Predictions
predictions = rf_model.predict(X)

# 6. Tabulate and Save Results
results_df = df.copy()
results_df.rename(columns={
    'Time': 'Time (min)',
    'Concentration': 'Concentration (mg/mL)',
    'Q': 'Actual_Q (mg/g)'
}, inplace=True)
results_df['Predicted_Q (mg/g)'] = predictions
results_df['Error (Q)'] = np.abs(results_df['Actual_Q (mg/g)'] - results_df['Predicted_Q (mg/g)'])

results_df.to_csv('rf_prediction_results.csv', index=False)

# 7. Visualization (Example for 1 mg/mL group)
subset = results_df[results_df['Concentration (mg/mL)'] == 1.0]
plt.plot(subset['Time (min)'], subset['Actual_Q (mg/g)'], 'bo-', label='Actual Data')
plt.plot(subset['Time (min)'], subset['Predicted_Q (mg/g)'], 'ms--', label='Random Forest Prediction')
plt.xlabel('Time (min)')
plt.ylabel('Cumulative Release (mg/g)')
plt.title('Random Forest Release Prediction (1 mg/mL)')
plt.legend()
plt.savefig('Random_Forest_prediction_plot.png')