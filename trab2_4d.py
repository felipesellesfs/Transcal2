import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# PROPRIEDADES DO FILME (água ~100°C)
# -------------------------------
g   = 9.81
rho = 957.9
mu  = 0.0002838
k_o = 0.679
r   = 2_257_000
T_s_K = 373.15
T_w_K = 371.15
delta_T_K = T_s_K - T_w_K

# -------------------------------
# Espessura do filme (Nusselt 1916)
# -------------------------------
def delta_of_x(x):
    return (4 * mu * k_o * delta_T_K * x / (rho**2 * g * r))**0.25

# -------------------------------
# Nusselt local para filme
# Nu_x = h(x)*x/k   com   h(x)=k/δ
# -------------------------------
def Nu_local(x):
    d = delta_of_x(x)
    return x / d

# -------------------------------
# Domínio em x
# -------------------------------
L = 2.0
nx = 300
x = np.linspace(0.01, L, nx)

delta = delta_of_x(x)
Nu = Nu_local(x)

# -------------------------------
# Gráfico do item 4D
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(1e3*delta, Nu, 'b', linewidth=2)

plt.xlabel("Espessura do filme δ (mm)")
plt.ylabel("Número de Nusselt local Nu_x")
plt.title("Relação entre Número de Nusselt e Espessura do Filme\nCondensação em filme laminar (Nusselt 1916)")

plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
