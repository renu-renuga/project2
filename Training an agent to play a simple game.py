import gymnasium as gym
import numpy as np

# Create FrozenLake Environment
env = gym.make("FrozenLake-v1", is_slippery=False)

# Q-Learning Parameters
learning_rate = 0.8
discount_factor = 0.95
epsilon = 1.0
epsilon_decay = 0.995
min_epsilon = 0.01
episodes = 5000

# Create Q-Table
q_table = np.zeros((env.observation_space.n, env.action_space.n))

print("Training Agent...\n")

# Training Phase
for episode in range(episodes):

    state, info = env.reset()
    done = False

    while not done:

        # Exploration vs Exploitation
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        # Update Q-Table
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])

        new_value = old_value + learning_rate * (
            reward + discount_factor * next_max - old_value
        )

        q_table[state, action] = new_value

        state = next_state

    # Reduce exploration rate
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

print("Training Complete!\n")

print("Learned Q-Table:")
print(q_table)

# Testing Phase
print("\nTesting Agent...\n")

wins = 0
test_episodes = 100

for episode in range(test_episodes):

    state, info = env.reset()
    done = False

    while not done:

        action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        state = next_state

        if reward == 1:
            wins += 1

print(f"Won {wins} out of {test_episodes} games")
print(f"Success Rate: {(wins / test_episodes) * 100:.2f}%")
