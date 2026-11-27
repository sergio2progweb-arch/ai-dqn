
import gymnasium as gym
import torch

from agent import Agent

env = gym.make("LunarLander-v3")

agent = Agent()

# Comprobar que ambas redes empiezan iguales
same_weights = all(
    torch.equal(p1, p2)
    for p1, p2 in zip(
        agent.policy_dqn.parameters(),
        agent.target_dqn.parameters()
    )
)

print("\n=== TARGET NETWORK ===")
print("Pesos iniciales idénticos:", same_weights)

# Llenar memoria con experiencias aleatorias
state, info = env.reset(seed=42)

print("\nGenerando experiencias...")

while len(agent.memory) < agent.config["min_replay_size"]:
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)
    agent.remember(
        state,
        action,
        reward,
        next_state,
        terminated,
        truncated
    )
    state = next_state

    if terminated or truncated:
        state, info = env.reset()


print("Experiencias:", len(agent.memory))

# Realizar varias actualizaciones
print("\n=== OPTIMIZACIÓN ===")

for i in range(5):
    loss = agent.optimize()
    print(
        f"Actualización {i + 1}: "
        f"Loss = {loss:.6f}"
    )

# Comprobar que policy ha cambiado
weights_changed = any(
    not torch.equal(p1, p2)
    for p1, p2 in zip(
        agent.policy_dqn.parameters(),
        agent.target_dqn.parameters()
    )
)

print("\n=== RESULTADO ===")
print("Policy y Target diferentes:", weights_changed)
print("Actualizaciones:", agent.learn_steps)

env.close()
