
import gymnasium as gym
import torch
import numpy as np

from pathlib import Path
from agent import Agent

""" Comprobar que realmente sabe aterrizar: separar el entrenamiento de la evaluación.

No queremos que el agente siga aprendiendo mientras comprobamos sus resultados.
Queremos cargar los pesos guardados y evaluar su comportamiento con:
- Epsilon = 0.
- Sin almacenar experiencias.
- Sin ejecutar optimize().
- Sin modificar los pesos.
- Renderizado gráfico de LunarLander.
"""

# ---------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------

agent = Agent()

model_path = Path("models/lunarlander_best.pth")

if not model_path.exists():
    raise FileNotFoundError(f"No existe el modelo: {model_path}")

# Entorno visual
env = gym.make(
    agent.config["env_id"],
    render_mode="human"
)

# Cargar modelo entrenado
state_dict = torch.load(
    model_path,
    map_location=agent.device,
    weights_only=True
)

agent.policy_dqn.load_state_dict(state_dict)
agent.policy_dqn.eval()

# Desactivar exploración
agent.epsilon = 0.0

# ---------------------------------------------
# EVALUACIÓN
# ---------------------------------------------

num_episodes = 10

rewards = []
steps_list = []

print("\n===================================")
print("       TEST LUNAR LANDER")
print("===================================")

for episode in range(1, num_episodes + 1):

    reward, steps = agent.run(
        env,
        train=False
    )

    rewards.append(reward)
    steps_list.append(steps)

    print(
        f"Episodio {episode:02d} | "
        f"Reward: {reward:8.2f} | "
        f"Pasos: {steps:4d}"
    )


# ---------------------------------------------
# RESULTADOS
# ---------------------------------------------

print("\n===================================")
print("       RESULTADOS DEL TEST")
print("===================================")

print(f"Recompensa media:  {np.mean(rewards):.2f}")
print(f"Desviación típica: {np.std(rewards):.2f}")
print(f"Mejor recompensa:  {np.max(rewards):.2f}")
print(f"Peor recompensa:   {np.min(rewards):.2f}")

print(f"Episodios >= 200: {sum(r >= 200 for r in rewards)}/{num_episodes}")

env.close()
