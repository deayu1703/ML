# ========================
# IMPORT LIBRARY
# ========================
import tensorflow as tf
import numpy as np

# ========================
# MEMBANGUN MODEL DQN
# ========================
model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(2, activation='linear')
])

# ========================
# COMPILE MODEL
# ========================
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.Huber()
)

# ========================
# SUMMARY MODEL
# ========================
model.summary()

# ========================
# INPUT DATA
# ========================
state = np.array([[1, 0, 0, 1]])

# ========================
# PREDIKSI
# ========================
q_values = model.predict(state)

print("State:", state)
print("Q-values:", q_values)