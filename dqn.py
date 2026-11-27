"""
LunarLander proporciona ocho valores:
1. Posición horizontal.
2. Posición vertical.
3. Velocidad horizontal.
4. Velocidad vertical.
5. Ángulo de la nave.
6. Velocidad angular.
7. Contacto de la pata izquierda.
8. Contacto de la pata derecha.

Nuestra red recibirá esos ocho valores y devolverá cuatro estimaciones Q.
Por ejemplo, una salida ficticia podría ser:
Acción	                Valor Q
No hacer nada	        1.25
Motor lateral izquierdo	0.42
Motor principal	        3.87
Motor lateral derecho	-0.65

¿Por qué tenemos cuatro salidas?
Porque DQN no predice directamente qué acción debe realizar el agente.
Predice el valor esperado de cada acción: Q(s,a)
Donde:
- s: estado actual.
- a: acción que podemos realizar.
- Q(s,a): recompensa futura esperada al ejecutar esa acción.
La selección se realiza con (elegimos la acción con mayor valor Q): action = torch.argmax(q_values).item()

Posibles retornos de valores Q negativos.
Q representa una recompensa futura esperada, que puede ser negativa debido a las penalizaciones del entorno.

Ver check_dqn.py
"""


import torch
import torch.nn as nn


class DQN(nn.Module):
    """
    Recibe dos parámetros:
    - input_size: número de variables de entrada (8).
    - output_size: número de acciones posibles (4).
    - hidden_size: nº de neuronas ocultas (podremos cambiar la arquitectura modificando únicamente el YAML)
    """
    def __init__(self, input_size, output_size, hidden_size=256):
        super(DQN, self).__init__()

        # Arquitectura de la red neuronal
        self.network = nn.Sequential(

            # Capa de entrada -> capa oculta
            nn.Linear(input_size, hidden_size), # Crea una capa completamente conectada con 8 entradas y 256 neuronas.

            # Función de activación
            nn.ReLU(),  # ReLU(x) = max(0,x)

            # Capa oculta -> capa de salida
            nn.Linear(hidden_size, output_size) # Genera cuatro valores Q, uno por cada acción.
        )

    def forward(self, x):   # recorrido de los datos por la red neuronal.
        return self.network(x)

