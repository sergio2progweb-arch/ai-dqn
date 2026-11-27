import gymnasium as gym
import numpy as np

# Crear entorno
env = gym.make(
    "LunarLander-v3",
    continuous=False,
    render_mode="human"
)

# Información del entorno
print("=== LUNAR LANDER ===")
print("Observaciones:", env.observation_space.shape)
print("Acciones:", env.action_space.n)
print("Espacio de observaciones:", env.observation_space)

# Reiniciar
state, info = env.reset(seed=42)

print("\nEstado inicial:")
print(state)

total_reward = 0
steps = 0

# Ejecutar un episodio con acciones aleatorias
try:
    while True:

        # Selección aleatoria
        action = env.action_space.sample()

        # Ejecutar acción
        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        state = next_state

        if terminated or truncated:
            break

    print("\n=== RESULTADO ===")
    print("Pasos:", steps)
    print("Recompensa:", round(total_reward, 2))
    print("Finalizado:", terminated)
    print("Interrumpido:", truncated)

finally:
    env.close()
