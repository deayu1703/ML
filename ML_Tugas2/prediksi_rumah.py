# ========================
# IMPORT
# ========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ========================
# GENERATE DATA
# ========================
np.random.seed(42)

data = {
    'luas_tanah': np.random.randint(50, 200, 100),
    'jumlah_kamar': np.random.randint(1, 5, 100),
    'jarak_ke_pusat_kota': np.round(np.random.uniform(1, 20, 100), 1),
    'tahun_dibangun': np.random.randint(1990, 2023, 100),
    'harga': 0
}

df = pd.DataFrame(data)

# ========================
# FEATURE ENGINEERING
# ========================
df['luas_x_kamar'] = df['luas_tanah'] * df['jumlah_kamar']

# ========================
# SIMULASI HARGA
# ========================
df['harga'] = (
    5 * df['luas_tanah'] +
    50 * df['jumlah_kamar'] -
    10 * df['jarak_ke_pusat_kota'] -
    0.5 * (2023 - df['tahun_dibangun']) +
    np.random.normal(0, 50, 100)
)

# ========================
# SPLIT DATA
# ========================
X = df.drop('harga', axis=1)
y = df['harga']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Data training:", X_train.shape)
print("Data testing:", X_test.shape)

# ========================
# PREPROCESSING
# ========================
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), [
            'luas_tanah',
            'jarak_ke_pusat_kota',
            'tahun_dibangun',
            'luas_x_kamar'
        ])
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ========================
# MODEL
# ========================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_processed, y_train)

# ========================
# PREDIKSI
# ========================
y_pred = model.predict(X_test_processed)

# ========================
# EVALUASI
# ========================
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nMETRIK EVALUASI:")
print(f"MSE       : {mse:.2f}")
print(f"RMSE      : {rmse:.2f} juta Rp")
print(f"R2 Score  : {r2:.2f}")
print(f"MAE       : {mae:.2f} juta Rp")

# ========================
# PREDIKSI DATA BARU
# ========================
data_baru = pd.DataFrame({
    'luas_tanah': [120, 80],
    'jumlah_kamar': [3, 2],
    'jarak_ke_pusat_kota': [5, 15],
    'tahun_dibangun': [2010, 2000]
})

data_baru['luas_x_kamar'] = data_baru['luas_tanah'] * data_baru['jumlah_kamar']

data_baru_processed = preprocessor.transform(data_baru)
prediksi_harga = model.predict(data_baru_processed)

print("\nPrediksi Harga Rumah (juta Rp):", prediksi_harga.round(2))

# ========================
# VISUALISASI (FIX ERROR)
# ========================
importance = model.feature_importances_
features = ['luas_tanah', 'jarak_ke_pusat_kota', 'tahun_dibangun', 'luas_x_kamar']

plt.barh(features, importance)
plt.xlabel("Importance Score")
plt.title("Kontribusi Fitur terhadap Prediksi Harga")
plt.show()

# ========================
# HYPERPARAMETER TUNING
# ========================
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10]
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=3
)

grid_search.fit(X_train_processed, y_train)

print("\nBest Params:", grid_search.best_params_)

# ========================
# RESIDUAL PLOT
# ========================
residuals = y_test - y_pred

plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()