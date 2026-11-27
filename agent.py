import random
import torch
import yaml
import numpy as np

from dqn import DQN
from experience_replay import ReplayMemory

"""
Integramos la red neuronal, la memoria y la selección de acciones. Implementamos también Epsilon-Greedy.

#----------------------------

>>> Target Network y aprendizaje de Bellman (Ésta es la parte más importante del algoritmo DQN).
Hasta ahora tenemos una red que predice valores Q, pero no hemos enseñado a esa red qué valores debería predecir.

Para ello necesitamos dos cosas:
- Una segunda red neuronal: target_dqn.
- Una función de optimización que compare las predicciones con los valores objetivo.

¿Por qué necesitamos dos redes?
Imagina que utilizamos la misma red para hacer dos cosas:
1. Calcular el valor Q actual.
2. Calcular el valor Q que debería alcanzar.
El problema es que estaríamos modificando constantemente la red que utilizamos como referencia.
    Esto puede provocar inestabilidad durante el entrenamiento.
La solución es mantener dos redes:
Red	        Función
policy_dqn	Aprende y actualiza sus pesos
target_dqn	Calcula los valores Q objetivo

La segunda red permanece congelada durante un intervalo de actualizaciones y
    recibe periódicamente una copia de los pesos de la primera.
Funcionamiento de las dos redes
    -> Policy Network: Red que estamos entrenando
    -> Predicción Q(s,a)
    -> Target Network: Calcula el mejor valor Q del siguiente estado
    -> Valor Q objetivo de Bellman
    -> Loss → Backpropagation → Actualización de Policy Network

#----------------------------

>>> La ecuación de Bellman
Esta es la fórmula fundamental que utilizaremos:
    Q_{target}(s,a) = r + gamma * Max_{a'}( Q_{target}(s',a') )

Cuando el estado es terminal: Q_{target}(s,a) = r
Donde:
- r: recompensa obtenida.
- gamma: factor de descuento.
- s': siguiente estado.
- a': posibles acciones siguientes.
- Q_{target}: valor estimado por la red objetivo.
En nuestro YAML tenemos: gamma: 0.99
    Esto significa que damos bastante importancia a las recompensas futuras.
Por ejemplo, si:
- Recompensa actual = 10.
- Mejor Q del siguiente estado = 20.
- Gamma = 0.99.
Entonces:   Q_{target} = 10 + 0.99 * 20 = 29.8
La red aprenderá a aproximar ese valor.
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
        
        # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        """
        Inicialmente ambas redes tienen exactamente los mismos pesos.
        Sin embargo, solamente actualizaremos policy_dqn.
        La red target_dqn se sincronizará periódicamente.
        """
        # Red objetivo
        self.target_dqn = DQN(
            self.input_size,
            self.output_size,
            self.config["hidden_size"]
        ).to(self.device)

        # Copiar pesos de la red de política
        self.target_dqn.load_state_dict( self.policy_dqn.state_dict() )

        # La red objetivo no se entrena directamente
        self.target_dqn.eval()

        # Contador de actualizaciones
        self.learn_steps = 0
        # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

        # Memoria de experiencias
        self.memory = ReplayMemory(
            self.config["replay_memory_size"]
        )

        # Epsilon
        self.epsilon = self.config["epsilon_start"]
        
        # ---------------------------------
        
        # Optimizador
        # - Adam: optimizador que ajusta los pesos.
        # - MSELoss: calcula el error cuadrático medio:
        #   MSE = (1/N} * Sum_{i,1,N}( (Q_i - Q_{target,i})^2 )
        self.optimizer = torch.optim.Adam(
            self.policy_dqn.parameters(),
            lr=self.config["learning_rate"]
        )

        # Función de pérdida
        self.loss_fn = torch.nn.MSELoss()

        print("=== AGENT INICIALIZADO ===")
        print("Dispositivo:", self.device)
        print("Entrada:    ", self.input_size)
        print("Acciones:   ", self.output_size)
        print("Epsilon:    ", self.epsilon)

    
    # --------------------------------
    # Optimización de la red neuronal
    # --------------------------------
    def optimize(self):
        # Comprobar que tenemos suficientes experiencias
        min_size = max(
            self.config["batch_size"],
            self.config["min_replay_size"]
        )

        if len(self.memory) < min_size:
            return None

        # Obtener batch aleatorio
        batch = self.memory.sample( self.config["batch_size"] )

        # Separar las experiencias
        states, actions, rewards, next_states, terminated, truncated = zip( *batch )
        # Estados, Acciones. Recompensas, Siguientes estados, Terminaciones, Interrupciones por límite de tiempo

        # Convertir a tensores
        states = torch.tensor( np.array(states), dtype=torch.float32, device=self.device )
        actions = torch.tensor( actions, dtype=torch.long, device=self.device ).unsqueeze(1)
        rewards = torch.tensor( rewards, dtype=torch.float32, device=self.device )
        next_states = torch.tensor( np.array(next_states), dtype=torch.float32, device=self.device )
        terminated = torch.tensor( terminated, dtype=torch.float32, device=self.device )

        # --------------------------------
        # Q actual
        # --------------------------------

        current_q_values = self.policy_dqn(states)

        # Seleccionar el Q de la acción ejecutada
        # La red devuelve cuatro valores Q por estado, pero nosotros solamente queremos el correspondiente a la acción que realmente ejecutamos.
        current_q_values = current_q_values.gather( 1, actions ).squeeze(1)

        # --------------------------------
        # Q objetivo (Bellman)
        # --------------------------------

        # La red objetivo solamente calcula valores. No queremos que PyTorch calcule gradientes para ella.
        with torch.no_grad():
            next_q_values = self.target_dqn(next_states)

            # Mejor acción futura
            max_next_q_values = next_q_values.max( dim=1 ).values
            gamma = self.config["gamma"]
            """ Nota:
            - Si terminated = 1, anulamos la recompensa futura.
            - Si terminated = 0, incorporamos la recompensa futura.
            No utilizamos truncated en esta máscara: cuando el episodio termina por límite de tiempo,
                mantenemos el bootstrap del siguiente estado.
            """
            target_q_values = rewards + ( gamma * max_next_q_values * (1 - terminated) )

        # --------------------------------
        # Calcular pérdida
        # --------------------------------

        loss = self.loss_fn( current_q_values, target_q_values )

        # --------------------------------
        # Backpropagation
        # --------------------------------

        # Ciclo de aprendizaje:
        self.optimizer.zero_grad()  # Limpiamos los gradientes anteriores.
        loss.backward()             # Calculamos los gradientes del error.
        self.optimizer.step()       # Adam actualiza los pesos de la red de política.

        # --------------------------------
        # Sincronizar Target Network
        # --------------------------------

        self.learn_steps += 1
        if self.learn_steps % self.config["network_sync_rate"] == 0:
            self.target_dqn.load_state_dict( self.policy_dqn.state_dict() )

        return loss.item()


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

        # Pérdidas generadas durante este episodio
        self.last_episode_losses = []

        while True:
            # Seleccionar acción
            #epsilon = self.epsilon if train else 0.0
            #action = self.select_action(state, epsilon)
            
            # 1. Seleccionar acción
            action = self.select_action(state)

            # 2. Ejecutar acción
            next_state, reward, terminated, truncated, info = env.step(action)

            # 3. Guardar experiencia y entrenar
            if train:
                self.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                    truncated
                )

                # Optimizar la red
                # optimize() devuelve None hasta que la memoria alcanza el tamaño mínimo.
                #   Por tanto, durante las primeras experiencias el agente solamente recopila información.
                loss = self.optimize()
                if loss is not None:
                    self.last_episode_losses.append(loss)

            # 4. Actualizar estado
            state = next_state

            total_reward += reward
            steps += 1

            # 5. Comprobar final del episodio
            if terminated or truncated:
                break

        return total_reward, steps