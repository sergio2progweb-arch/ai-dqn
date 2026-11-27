
import gymnasium as gym
import random

from experience_replay import ReplayMemory


# Configuración
CAPACITY = 1000
BATCH_SIZE = 32

# Crear entorno
env = gym.make("LunarLander-v3")

# Crear memoria
memory = ReplayMemory(CAPACITY)

# Reiniciar entorno
state, info = env.reset(seed=42)

# Generar experiencias aleatorias
for step in range(200):

    action = env.action_space.sample()

    next_state, reward, terminated, truncated, info = env.step(action)

    """
    Gymnasium devuelve dos indicadores:
    - terminated: el episodio ha terminado por una condición propia del entorno (aterrizaje, accidente, etc.).
    - truncated: el episodio ha terminado por alcanzar el límite de tiempo.
    """
    done = terminated or truncated

    # Guardar experiencia
    experience = (
        state,
        action,
        reward,
        next_state,
        done
    )

    memory.append(experience)

    state = next_state

    if done:
        state, info = env.reset()


# Comprobar memoria
print("=== EXPERIENCE REPLAY ===")
print("Capacidad máxima:", CAPACITY)
print("Experiencias almacenadas:", len(memory))

# Extraer batch
batch = memory.sample(BATCH_SIZE)

print("\n=== BATCH ===")
print("Tamaño:", len(batch))

# Inspeccionar primera experiencia
state, action, reward, next_state, done = batch[0]

print("\n=== PRIMERA EXPERIENCIA ===")
print("Estado:", state)
print("Acción:", action)
print("Recompensa:", reward)
print("Siguiente estado:", next_state)
print("Finalizado:", done)

env.close()


"""
Ejemplo de resultado:
Acción: 2
Recompensa: 3.3718
Finalizado: False
-> La acción 2 es activar el motor principal.
    La recompensa positiva indica que esa transición ha recibido una recompensa favorable según las reglas de LunarLander.
    Todavía no significa que la nave esté aterrizando correctamente.



>>> Una mejora que vamos a introducir antes de seguir:
    almacenaremos terminated y truncated por separado en lugar de guardar únicamente done.
    Esto nos permitirá calcular correctamente los objetivos de Bellman más adelante.
"""