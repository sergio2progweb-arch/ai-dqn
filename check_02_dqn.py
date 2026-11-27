
import torch

from dqn import DQN


# Seleccionar dispositivo automáticamente
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Dimensiones de LunarLander
input_size = 8
output_size = 4

# Crear red neuronal
policy_dqn = DQN(
    input_size=input_size,
    output_size=output_size
).to(device)


print("=== CONFIGURACIÓN DQN ===")
print("Dispositivo:", device)
print("Entrada:", input_size)
print("Salida:", output_size)

print("\nArquitectura:")
print(policy_dqn)


# --------------------------------
# PRUEBA 1: Un único estado
# --------------------------------

state = torch.rand(input_size).to(device)

with torch.no_grad():
    q_values = policy_dqn(state)

print("\n=== PRUEBA INDIVIDUAL ===")
print("Estado:", state)
print("Valores Q:", q_values)
print("Mejor acción:", torch.argmax(q_values).item())


# --------------------------------
# PRUEBA 2: Batch de 32 estados
# --------------------------------

batch_states = torch.rand(32, input_size).to(device)

with torch.no_grad():
    batch_q_values = policy_dqn(batch_states)

print("\n=== PRUEBA BATCH ===")
print("Entrada:", batch_states.shape)
print("Salida:", batch_q_values.shape)

print("\nPrimeras predicciones:")
print(batch_q_values[:5])
