import gymnasium as gym

from agent import Agent


# Crear entorno
env = gym.make(
    "LunarLander-v3",
    continuous=False
)

# Crear agente
agent = Agent()

# Ejecutar varios episodios
NUM_EPISODES = 5

print("\n=== PRUEBA DEL AGENTE ===")

try:

    for episode in range(1, NUM_EPISODES + 1):

        reward, steps = agent.run(
            env,
            train=True
        )

        print(
            f"Episodio:   {episode:02d} | "
            f"Recompensa: {reward:8.2f} | "
            f"Pasos:      {steps:4d} | "
            f"Memoria:    {len(agent.memory):4d} | "
            f"Epsilon:    {agent.epsilon:.3f}"
        )

finally:
    env.close()


print("\n=== PRUEBA FINALIZADA ===")
print("Experiencias almacenadas:", len(agent.memory))
