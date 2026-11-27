"""
Experience Replay (memoria de experiencias)

¿Qué problema resuelve?
Imagina que el agente está aprendiendo a aterrizar:
1. Se encuentra a gran altura.
2. Activa el motor principal.
3. Desciende más lentamente.
4. Corrige su posición lateral.
5. Finalmente aterriza.
Cada uno de esos pasos genera una experiencia.

Si entrenáramos la red inmediatamente después de cada paso, las experiencias serían muy correlacionadas entre sí.
Esto puede provocar un aprendizaje inestable.

Experience Replay soluciona este problema almacenando las experiencias y seleccionando posteriormente muestras aleatorias.
¿Qué almacenaremos?
Cada experiencia tendrá cinco elementos: e_t = (s_t,a_t,r_t,s_{t+1},d_t)
Elemento	Significado
state	    Estado actual
action	    Acción ejecutada
reward	    Recompensa obtenida
next_state	Estado posterior
done	    Si el episodio ha terminado <<< VER ABAJO MODIFICACIÓN


¿Cómo funciona la memoria?
Experience Replay Buffer
    -> Experiencias del agente
        Estado · Acción · Recompensa · Siguiente estado · Finalización
    -> Memoria circular (deque)
        Experiencia 1, Experiencia 2, ..., Experiencia N
        Capacidad máxima configurable: 100.000 experiencias
    -> Random Sampling
        32 Experiencias seleccionadas aleatoriamente (batch)
    -> Deep Q-Network
        Entrenamiento mediante retropropagación

Cada experiencia será:
experience = (
    state,
    action,
    reward,
    next_state,
    terminated,
    truncated
)

¿Por qué dos indicadores?
- terminated: el entorno ha alcanzado un estado terminal real. No debemos calcular recompensa futura.
- truncated: se ha interrumpido el episodio por un límite externo, como el máximo de pasos. En ese caso, normalmente sí debemos permitir el cálculo de recompensa futura.

Para terminar cada episodio seguiremos utilizando:
    episode_done = terminated or truncated
"""

from collections import deque
import random

class ReplayMemory:

    def __init__(self, capacity):
        # Memoria con capacidad máxima
        self.memory = deque(maxlen=capacity)
        # cuando se alcanza la capacidad máxima, elimina automáticamente las experiencias más antiguas

    def append(self, experience):
        # Almacenar una experiencia
        self.memory.append(experience)

    def sample(self, batch_size):   # obtiene un conjunto aleatorio sin reemplazo
        # Seleccionar experiencias aleatorias
        return random.sample(self.memory, batch_size)

    def __len__(self):
        # Número de experiencias almacenadas
        return len(self.memory)


