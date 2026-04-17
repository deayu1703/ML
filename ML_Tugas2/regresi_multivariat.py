import pandas as pd
from sklearn.linear_model import LinearRegression

# Data contoh multivariat
data = {
    'Luas (m2)': [50, 70, 90, 110, 130],
    'Kamar': [2, 3, 3, 4, 4],
    'Jarak (km)': [10, 5, 3, 2, 1],
    'Harga (juta Rp)': [300, 420, 500, 600, 750]
}

df = pd.DataFrame(data)

# Pisahkan fitur (X) dan target (Y)
X = df[['Luas (m2)', 'Kamar', 'Jarak (km)']]
Y = df['Harga (juta Rp)']

# Latih model
model = LinearRegression()
model.fit(X, Y)

# Koefisien regresi
print(f"Intercept (β0): {model.intercept_:.2f}")
print(f"Koefisien (β1, β2, β3): {model.coef_}")

# Prediksi untuk rumah: 100m², 3 kamar, jarak 4 km
prediksi = model.predict([[100, 3, 4]])
print(f"Prediksi harga: Rp {prediksi[0]:.0f} juta")

from sklearn.metrics import mean_squared_error

# Prediksi semua data
Y_pred = model.predict(X)

# Hitung MSE
mse = mean_squared_error(Y, Y_pred)
print(f"MSE: {mse:.2f}")

import numpy as np

# Hitung RMSE
rmse = np.sqrt(mse)
print(f"RMSE: {rmse:.2f}")