"""
Tenemos dos modelos guardados:
- lunarlander_best.pth: pesos del mejor episodio individual.
- lunarlander_final.pth: pesos al finalizar el entrenamiento, en el episodio 498.
Vamos a evaluar ambos durante 100 episodios, sin renderizado y sin aprendizaje.
"""
import gymnasium as gym
import torch
import numpy as np

from pathlib import Path
from agent import Agent

# -----------------------------------------
# CONFIGURACIÓN
# -----------------------------------------

agent = Agent()

env = gym.make(agent.config["env_id"])

models = {
    "BEST": Path("models/lunarlander_best.pth"),
    "FINAL": Path("models/lunarlander_final.pth")
}

num_episodes = 100

results = {}

# -----------------------------------------
# EVALUACIÓN
# -----------------------------------------

for model_name, model_path in models.items():

    print(f"\nEvaluando modelo: {model_name}")

    if not model_path.exists():
        print(f"No encontrado: {model_path}")
        continue

    state_dict = torch.load(
        model_path,
        map_location=agent.device,
        weights_only=True
    )

    agent.policy_dqn.load_state_dict(state_dict)
    agent.policy_dqn.eval()

    agent.epsilon = 0.0

    rewards = []

    for episode in range(num_episodes):
        reward, steps = agent.run(
            env,
            train=False
        )

        rewards.append(reward)

    rewards = np.array(rewards)

    results[model_name] = rewards

    print(f"Media:             {rewards.mean():.2f}")
    print(f"Desviación típica: {rewards.std():.2f}")
    print(f"Mediana:           {np.median(rewards):.2f}")
    print(f"Mejor:             {rewards.max():.2f}")
    print(f"Peor:              {rewards.min():.2f}")
    print(f"Episodios >= 200:  {np.sum(rewards >= 200)}/{num_episodes}")


# -----------------------------------------
# COMPARACIÓN
# -----------------------------------------

print("\n===================================")
print("       COMPARACIÓN FINAL")
print("===================================")

for name, rewards in results.items():
    print(
        f"{name:8s} | "
        f"Media: {rewards.mean():8.2f} | "
        f"Éxitos: {np.sum(rewards >= 200):3d}/{num_episodes}"
    )

env.close()
