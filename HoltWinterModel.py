# Monthly Holt-Winters forecasting for PM2.5 (Delhi)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

# Path to file
file_path = '/content/drive/MyDrive/city_day (1).csv'

# Load and preprocess
df = pd.read_csv(file_path)

df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df[df['City'] == 'Delhi'].copy()

# Keeping only date and PM2.5
df = df[['Datetime', 'PM2.5']].dropna()

# Resample to monthly average (end of month). Using month start .
monthly = df.set_index('Datetime').resample('M')['PM2.5'].mean()

# Inspect
print("Monthly series length:", len(monthly))
print(monthly.head())

# Split into train/test to validate
train = monthly[:'2023-12-31']
test  = monthly['2024-01-01':]

# Fit Holt-Winters (additive trend and seasonality)
seasonal_periods = 12
model = ExponentialSmoothing(train,
                             trend='add',
                             seasonal='add',
                             seasonal_periods=seasonal_periods,
                             initialization_method="estimated")
hw_fit = model.fit(optimized=True)

# Forecast next 72 months (6 years)
steps = 72
forecast_index = pd.date_range(start=monthly.index.max() + pd.offsets.MonthBegin(1), periods=steps, freq='M')
forecast = hw_fit.forecast(steps)


if len(test) > 0:


    in_sample_pred = hw_fit.fittedvalues
    # Compare test months that exist in forecast horizon (if any)
    # For simple validation, compute RMSE over test period by re-fitting with end of training before test.
    common_idx = test.index.intersection(in_sample_pred.index)
    if len(common_idx) > 0:
        rmse_val = np.sqrt(mean_squared_error(test.loc[common_idx], in_sample_pred.loc[common_idx]))
        print("In-sample RMSE (on available overlapping months):", rmse_val)

# Plot of historical monthly series and forecast
plt.figure(figsize=(14,6))
plt.plot(monthly.index, monthly.values, label='Observed Monthly PM2.5 (Delhi)', color='tab:blue')
# plot of fitted values over training period
plt.plot(hw_fit.fittedvalues.index, hw_fit.fittedvalues.values, label='HW Fitted (train)', color='tab:green', alpha=0.7)
# forecast
plt.plot(forecast_index, forecast.values, label='HW Forecast (2025-2030)', color='tab:red', linestyle='--')
plt.axvline(monthly.index.max(), color='k', linestyle=':', linewidth=1)
plt.title('Delhi PM2.5: Monthly Observations and Holt-Winters Forecast')
plt.xlabel('Date')
plt.ylabel('PM2.5 (µg/m³)')
plt.legend()
plt.grid(True)
plt.show()

# Converting monthly forecast to yearly averages for 2025-2030 for comparison with earlier yearly numbers
forecast_monthly_series = pd.Series(forecast.values, index=forecast_index)
forecast_yearly = forecast_monthly_series.resample('Y').mean()  # year-end based averages
forecast_yearly.index = forecast_yearly.index.year
print("\nYearly average PM2.5 forecasts (2025-2030):")
print(forecast_yearly)

# plot of yearly historical + forecast
yearly_hist = monthly.resample('Y').mean()
yearly_hist.index = yearly_hist.index.year
plt.figure(figsize=(10,5))
plt.plot(yearly_hist.index, yearly_hist.values, marker='o', label='Historical Yearly Avg (from monthly)')
plt.plot(forecast_yearly.index, forecast_yearly.values, marker='x', linestyle='--', label='Forecast Yearly Avg (2025-2030)')
plt.title('Yearly Average PM2.5: Historical vs Forecast')
plt.xlabel('Year')
plt.ylabel('PM2.5 (µg/m³)')
plt.grid(True)
plt.legend()
plt.show()
