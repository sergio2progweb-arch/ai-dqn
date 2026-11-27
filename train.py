import csv
import gymnasium as gym
import numpy as np
import time
import torch
from agent import Agent
from pathlib import Path

# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

agent = Agent()

env = gym.make(agent.config["env_id"])

num_episodes = agent.config["num_episodes"]
stop_on_reward = agent.config["stop_on_reward"]
save_every = agent.config["save_every"]

# Directorios
models_dir = Path("models")
results_dir = Path("results")

models_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

# Resultados
episode_rewards = []
episode_losses = []
epsilon_history = []

best_reward = float("-inf")

print("\n===================================")
print("       DQN LUNAR LANDER")
print("===================================")

print(f"Dispositivo: {agent.device}")
print(f"Episodios:   {num_episodes}")
print(f"Batch size:  {agent.config['batch_size']}")
print(f"Gamma:       {agent.config['gamma']}")
print(f"Epsilon:     {agent.epsilon}")

# --------------------------------------------------
# ENTRENAMIENTO
# --------------------------------------------------

t_inicio = time.perf_counter()
for episode in range(1, num_episodes + 1):

    # Ejecutar episodio
    reward, steps = agent.run(env, train=True)

    # Decaimiento de epsilon por episodio
    agent.epsilon = max(
        agent.config["epsilon_min"],
        agent.epsilon * agent.config["epsilon_decay"]
    )

    # Guardar métricas
    episode_rewards.append(reward)

    mean_loss = (
        np.mean(agent.last_episode_losses)
        if agent.last_episode_losses
        else np.nan
    )

    episode_losses.append(mean_loss)
    epsilon_history.append(agent.epsilon)

    # Media móvil de los últimos 100 episodios
    recent_rewards = episode_rewards[-100:]
    mean_reward = np.mean(recent_rewards)

    # Mejor recompensa individual
    if reward > best_reward:
        best_reward = reward
        torch.save(
            agent.policy_dqn.state_dict(),
            models_dir / "lunarlander_best.pth"
        )

    # Información por pantalla
    if episode % 10 == 0 or episode == 1:
        print(
            f"Episodio {episode:4d} | "
            f"Reward: {reward:8.2f} | "
            f"Media 100: {mean_reward:8.2f} | "
            f"Loss: {mean_loss:9.4f} | "
            f"Epsilon: {agent.epsilon:.3f} | "
            f"Pasos: {steps:4d}"
        )

    # Checkpoint periódico
    if episode % save_every == 0:
        torch.save(
            agent.policy_dqn.state_dict(),
            models_dir / f"lunarlander_ep_{episode}.pth"
        )

    # Criterio de finalización:
    # media de recompensa de los últimos 100 episodios
    if len(episode_rewards) >= 100:
        if mean_reward >= stop_on_reward:
            print("\n¡Entorno resuelto!")
            print(
                f"Media de los últimos 100 episodios: "
                f"{mean_reward:.2f}"
            )
            break

# End
t_fin = time.perf_counter()
print( f"Tiempo transcurrido: {t_fin - t_inicio:.6f} s" )

# --------------------------------------------------
# GUARDAR MODELO FINAL
# --------------------------------------------------

torch.save(
    agent.policy_dqn.state_dict(),
    models_dir / "lunarlander_final.pth"
)

# --------------------------------------------------
# GUARDAR RESULTADOS CSV
# --------------------------------------------------

with open( results_dir / "training_results.csv", "w", newline="", encoding="utf-8" ) as file:
    writer = csv.writer(file)
    writer.writerow([
        "episode",
        "reward",
        "mean_loss",
        "epsilon"
    ])

    for i in range(len(episode_rewards)):
        writer.writerow([
            i + 1,
            episode_rewards[i],
            episode_losses[i],
            epsilon_history[i]
        ])


env.close()

print("\n===================================")
print("       ENTRENAMIENTO FINALIZADO")
print("===================================")
"""
Hay tres métricas especialmente importantes:
Métrica	    Qué esperamos
Reward	    Que tienda a aumentar.
Loss	    Que se estabilice progresivamente, aunque puede fluctuar.
Epsilon	    Que disminuya desde 1.0 hasta 0.05.


Importante sobre el criterio de éxito:
    LunarLander suele considerarse resuelto cuando la recompensa media de 100 episodios alcanza 200.
    Por eso no detenemos el entrenamiento por conseguir una recompensa de 200 en un único episodio.
"""

print(f"Episodios ejecutados: {len(episode_rewards)}")
print(f"Mejor recompensa:     {best_reward:.2f}")
print(f"Última media (100):   {np.mean(episode_rewards[-100:]):.2f}")
print(f"Epsilon final:        {agent.epsilon:.4f}")

print("\nModelo guardado en:", models_dir)
print("Resultados guardados en:", results_dir)
