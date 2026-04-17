import numpy as np

# Definisi environment (maze 3x3)
# 0 = jalan, 1 = tembok, 2 = goal
maze = np.array([
    [0, 1, 0],
    [0, 0, 0],
    [1, 0, 2]
])

# Q-table (9 state, 4 aksi)
q_table = np.zeros((9, 4))  # 4 aksi: up, down, left, right

# Hyperparameters
alpha = 0.1
gamma = 0.9
epsilon = 0.1

# Fungsi untuk ambil aksi
def take_action(state, action, maze):
    row, col = divmod(state, 3)

    if action == 0:   # up
        row = max(row - 1, 0)
    elif action == 1: # down
        row = min(row + 1, 2)
    elif action == 2: # left
        col = max(col - 1, 0)
    elif action == 3: # right
        col = min(col + 1, 2)

    # Kalau kena tembok, balik ke posisi awal
    if maze[row, col] == 1:
        return state, -1, False

    # Kalau sampai goal
    if maze[row, col] == 2:
        return row * 3 + col, 10, True

    return row * 3 + col, -0.1, False


# Training
for episode in range(1000):
    state = 0
    done = False

    while not done:
        # Epsilon-greedy
        if np.random.rand() < epsilon:
            action = np.random.randint(4)
        else:
            action = np.argmax(q_table[state])

        next_state, reward, done = take_action(state, action, maze)

        # Update Q-table
        q_table[state, action] += alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        state = next_state

print("Q-table hasil training:")
print(q_table)