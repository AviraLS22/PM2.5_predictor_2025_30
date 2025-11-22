import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# Load & preprocess

df = pd.read_csv('/content/drive/MyDrive/city_day (1).csv')
df['Datetime'] = pd.to_datetime(df['Datetime'])

# Filter for Delhi
df_delhi = df[df['City'] == 'Delhi'].copy()
df_delhi['Year'] = df_delhi['Datetime'].dt.year

# Yearly average PM2.5
yearly_pm = df_delhi.groupby('Year')['PM2.5'].mean().reset_index()

print(yearly_pm)

# Graph: Pollution Trend

plt.figure(figsize=(10,5))
plt.plot(yearly_pm['Year'], yearly_pm['PM2.5'], marker='o', linewidth=2)
plt.title("Delhi PM2.5 Trend (2015–2024)")
plt.xlabel("Year")
plt.ylabel("Average PM2.5")
plt.grid(True)
plt.show()

# TIME SERIES MODEL

X = yearly_pm[['Year']]
y = yearly_pm['PM2.5']

model = LinearRegression()
model.fit(X, y)

# FUTURE PREDICTION (2025–2030)

future_years = pd.DataFrame({'Year': np.arange(2025, 2031)})
future_predictions = model.predict(future_years)

future_years['Predicted_PM2.5'] = future_predictions

print("\nFuture Pollution Predictions:")
print(future_years)

# Graph: Future Forecast

plt.figure(figsize=(10,5))
plt.plot(yearly_pm['Year'], yearly_pm['PM2.5'], label="Actual (2015–2024)", marker='o')
plt.plot(future_years['Year'], future_years['Predicted_PM2.5'],
         label="Predicted (2025–2030)", marker='x', linestyle='--', color='red')

plt.title("Actual vs Predicted PM2.5 (Delhi)")
plt.xlabel("Year")
plt.ylabel("PM2.5")
plt.legend()
plt.grid(True)
plt.show()
