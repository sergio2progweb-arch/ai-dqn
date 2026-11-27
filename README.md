Cómo se organizará el agente
El agente será el encargado de coordinar:
- La red neuronal de política (policy_dqn).
- La memoria (ReplayMemory).
- La selección de acciones.
- La interacción con Gymnasium.
- La acumulación de recompensas.


Arquitectura
	-> Gymnasium – LunarLander: Estado actual (8 variables)
	-> Agent: Coordina decisiones y experiencias
	->
		-> Policy DQN: Predice valores Q
		-> Replay Memory: Almacena experiencias
	-> Acción seleccionada: Una de las cuatro acciones disponibles


El proceso será:
1. Ejecutar un episodio de LunarLander.
2. Elegir acciones mediante epsilon-greedy.
3. Guardar cada experiencia en Replay Memory.
4. Cuando haya al menos 1.000 experiencias, comenzar a entrenar la red.
5. Actualizar la Target Network cada 1.000 optimizaciones.
6. Reducir epsilon progresivamente para pasar de exploración a explotación.
7. Registrar recompensas, pérdidas y evolución del entrenamiento.
8. Guardar el mejor modelo.
