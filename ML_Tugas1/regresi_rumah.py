from sklearn.linear_model import LinearRegression
import numpy as np

# Data contoh (luas rumah dalam m2)
X = np.array([[50], [70], [90]])

# Harga rumah (dalam juta)
y = np.array([300, 420, 500])

# Buat model
model = LinearRegression()
model.fit(X, y)

# Prediksi rumah ukuran 80 m2
prediksi = model.predict(np.array([[80]]))

print(f"Prediksi harga rumah: Rp {prediksi[0]:.0f} juta")