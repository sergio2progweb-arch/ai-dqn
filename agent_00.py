import random
import torch
import yaml
import numpy as np

from dqn import DQN
from experience_replay import ReplayMemory

"""
Integramos la red neuronal, la memoria y la selección de acciones.
Implementamos también Epsilon-Greedy
"""
class Agent:

    def __init__(self, config_path="hyperparameters.yml"):

        # Cargar configuración
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.config = config["lunarlander"]

        # Dispositivo
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Dimensiones
        self.input_size = self.config["input_size"]
        self.output_size = self.config["output_size"]

        # Red neuronal de política
        self.policy_dqn = DQN(
            self.input_size,
            self.output_size,
            self.config["hidden_size"]  # podremos cambiar la arquitectura modificando únicamente el YAML
        ).to(self.device)

        # Memoria de experiencias
        self.memory = ReplayMemory(
            self.config["replay_memory_size"]
        )

        # Epsilon
        self.epsilon = self.config["epsilon_start"]

        print("=== AGENT INICIALIZADO ===")
        print("Dispositivo:", self.device)
        print("Entrada:    ", self.input_size)
        print("Acciones:   ", self.output_size)
        print("Epsilon:    ", self.epsilon)

    # --------------------------------
    # Selección de acciones
    # --------------------------------
    def select_action(self, state, epsilon=None):

        if epsilon is None:
            epsilon = self.epsilon

        # Epsilon-Greedy:
        # Permite que el agente explore al principio y aproveche progresivamente lo aprendido
        
        # Exploración: si epsilon vale 1, siempre exploramos.
        if random.random() < epsilon:
            return random.randrange(self.output_size)

        # Explotación: seleccionamos la acción que tiene el valor Q más elevado.
        state_tensor = torch.tensor(
            np.asarray(state),
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_dqn(state_tensor)

        return q_values.argmax(dim=1).item()

    # --------------------------------
    # Guardar experiencia
    # --------------------------------
    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
        truncated
    ):

        experience = (
            np.array(state, dtype=np.float32),
            action,
            reward,
            np.array(next_state, dtype=np.float32),
            terminated,
            truncated
        )

        self.memory.append(experience)

    # --------------------------------
    # Ejecutar episodio
    # --------------------------------
    """
    Nota: el parámetro render queda reservado para organizar la visualización posterior.
    La ventana se controla al crear el entorno mediante render_mode
    """
    def run(self, env, train=True, render=False):

        state, info = env.reset()

        total_reward = 0
        steps = 0

        while True:
            epsilon = self.epsilon if train else 0.0
            
            # Seleccionar acción
            action = self.select_action(state, epsilon)

            # Ejecutar acción
            next_state, reward, terminated, truncated, info = env.step(action)

            # Guardar experiencia
            if train:
                self.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                    truncated
                )

            total_reward += reward
            steps += 1

            state = next_state

            if terminated or truncated:
                break

        return total_reward, steps
