# ========================================
# Crop Yields & Price Forecasting System
# ========================================

# 1️⃣ IMPORT LIBRARIES
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA

# ========================================
# 2️⃣ LOAD & CLEAN DATA
# ========================================

# --- Crop Production Data ---
crop = pd.read_csv("data/APY.csv")
crop.rename(columns={'District ':'District','Crop_Year':'Year','Area ':'Area'}, inplace=True)
crop.dropna(inplace=True)

# --- Weather Data ---
weather_train = pd.read_csv("data/DailyDelhiClimateTrain.csv")
weather_test = pd.read_csv("data/DailyDelhiClimateTest.csv")
weather = pd.concat([weather_train, weather_test], ignore_index=True)
weather.rename(columns={'date':'Date','meantemp':'Temperature','humidity':'Humidity',
                        'wind_speed':'WindSpeed','meanpressure':'Pressure'}, inplace=True)
weather.dropna(inplace=True)
weather['Date'] = pd.to_datetime(weather['Date'])
weather['Year'] = weather['Date'].dt.year

# --- Market Price Data (Agmarknet) ---
price = pd.read_csv("data/Marketwise_Price_Arrival.csv", skiprows=2)

# Identify date columns
date_cols = [col for col in price.columns if 'Arrival on' in col]

# Keep only relevant columns
price = price[['Commodity', 'Commodity Group', 'MSP (Rs./Quintal) 2026-27'] + date_cols]

# Melt wide format to long format
price_melted = price.melt(
    id_vars=['Commodity', 'Commodity Group', 'MSP (Rs./Quintal) 2026-27'],
    value_vars=date_cols,
    var_name='Date',
    value_name='Price'
)

# Clean Date column
price_melted['Date'] = price_melted['Date'].str.replace('Arrival on ','')
price_melted['Date'] = pd.to_datetime(price_melted['Date'], format='%d %b, %Y')

# Convert Price to numeric
price_melted['Price'] = pd.to_numeric(price_melted['Price'], errors='coerce')
price_melted.dropna(subset=['Price'], inplace=True)

print("Crop Shape:", crop.shape)
print("Weather Shape:", weather.shape)
print("Price Shape:", price_melted.shape)
print("\nPrice Columns after melt:", price_melted.columns)

# ========================================
# 3️⃣ FEATURE ENGINEERING
# ========================================

# Calculate Yield (Production / Area)
crop['Yield'] = crop['Production'] / crop['Area']

# Encode categorical variables
le_state = LabelEncoder()
le_crop = LabelEncoder()
crop['State_enc'] = le_state.fit_transform(crop['State'])
crop['Crop_enc'] = le_crop.fit_transform(crop['Crop'])

# Aggregate weather by year
weather_year = weather.groupby('Year').agg({
    'Temperature':'mean',
    'Humidity':'mean'
}).reset_index()

# Merge crop and weather
data = crop.merge(weather_year, on='Year', how='left')
print("\nMerged Crop + Weather Data Shape:", data.shape)
print(data.head())

# ========================================
# 4️⃣ YIELD PREDICTION MODEL
# ========================================

# Features and target
X = data[['State_enc','Crop_enc','Area','Temperature','Humidity']]
y = data['Yield']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# Model Evaluation
print("\n--- Yield Prediction ---")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Plot Actual vs Predicted
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Random Forest Yield Prediction")
plt.grid(True)
plt.show()

# ========================================
# 5️⃣ PRICE FORECASTING (TIME SERIES)
# ========================================

# Prepare price time series
price_ts = price_melted.groupby('Date')['Price'].mean()
# Ensure daily frequency
price_ts = price_ts.asfreq('D', fill_value=np.nan)

# Forward fill missing values
price_ts = price_ts.ffill()

# Plot historical price trend
plt.figure(figsize=(10,5))
plt.plot(price_ts, color='blue')
plt.title("Historical Crop Price Trend")
plt.xlabel("Date")
plt.ylabel("Price (Rs./Quintal)")
plt.grid(True)
plt.show()

# ARIMA Model
model = ARIMA(price_ts, order=(5,1,0))
model_fit = model.fit()

# Forecast next 180 days (~6 months)
forecast = model_fit.forecast(steps=180)

# Plot forecast
plt.figure(figsize=(10,5))
plt.plot(price_ts, label='Historical Price', color='blue')
plt.plot(forecast, label='Forecast Price', color='red')
plt.title("Crop Price Forecast (Next 6 Months)")
plt.xlabel("Date")
plt.ylabel("Price (Rs./Quintal)")
plt.legend()
plt.grid(True)
plt.show()

# Print first 5 forecasted prices
print("\n--- Next 5 Forecasted Prices ---")
print(forecast.head())
