import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ---------------------------
# 1. Faixas de Re e Pr
# ---------------------------
Re_min, Re_max = 1e2, 1e4
n_Re = 300
Re = np.logspace(np.log10(Re_min), np.log10(Re_max), n_Re)

Pr_min, Pr_max = 0.7, 100.0
n_Pr = 300
Pr = np.logspace(np.log10(Pr_min), np.log10(Pr_max), n_Pr)

RE, PR = np.meshgrid(Re, Pr)

# ---------------------------
# 2. Correlação "laminar" + reescala gráfica
#    Nu_base = 0.664 Re^1/2 Pr^1/3
#    Para parecer com o mapa da profa, aplico fator de escala
# ---------------------------
Nu_base = 0.664 * RE**0.5 * PR**(1.0/3.0)

scale_factor = 0.02   # <<-- fator puramente gráfico
Nu = scale_factor * Nu_base

NU = Nu

# Limites de Nu a partir do próprio campo
Nu_min_plot = 1e-1
Nu_max_plot = max(NU.max(), 1.0) * 1.1

# ---------------------------
# 3. Figura Re × Nu com Pr como colormap
# ---------------------------
fig, ax = plt.subplots(figsize=(12, 5))

cf = ax.pcolormesh(
    RE, NU, PR,
    norm=LogNorm(vmin=Pr_min, vmax=Pr_max),
    cmap='turbo',       # pode trocar para 'plasma' se preferir
    shading='auto'
)

# Contornos de Pr
pr_levels = [0.7, 1, 2, 5, 10, 20, 50, 100]
cs = ax.contour(
    RE, NU, PR,
    levels=pr_levels,
    colors='k',
    linewidths=0.7,
    alpha=0.6
)
ax.clabel(cs, fmt='%g', fontsize=8)

# ---------------------------
# 4. Limite laminar e região "impossível"
# ---------------------------
# Tomo como referência o menor Pr (gases/ar)
Nu_laminar = scale_factor * 0.664 * Re**0.5 * Pr_min**(1.0/3.0)

# Região impossível: abaixo da curva
Nu_floor = Nu_min_plot * np.ones_like(Re)
ax.fill_between(
    Re,
    Nu_floor,
    Nu_laminar,
    where=Nu_laminar > Nu_floor,
    color='lightgray',
    alpha=0.7
)

ax.plot(
    Re, Nu_laminar,
    'k--',
    linewidth=2,
    label='Limite Laminar (Pr → 0)'
)

ax.text(
    1.3e2, 1.2*Nu_min_plot,
    "Região Impossível\n(Abaixo do Limite Laminar)",
    fontsize=9,
    color='dimgray',
    ha='left', va='bottom'
)

# ---------------------------
# 5. Aparência dos eixos
# ---------------------------
ax.set_xscale('log')
ax.set_yscale('log')

ax.set_xlim(Re_min, Re_max)
ax.set_ylim(Nu_min_plot, Nu_max_plot)

ax.set_xlabel(r"Número de Reynolds $Re_L$")
ax.set_ylabel(r"Número de Nusselt $Nu_L$")

ax.set_title(
    "Mapa de Operação (Gases a Óleos)\n"
    "Interação Reynolds vs Nusselt vs Prandtl"
)

ax.grid(True, which='both', linestyle='--', alpha=0.3)

# ---------------------------
# 6. Anotações de faixas de Pr (opcionais)
# ---------------------------
ax.text(
    3e3, 0.3,
    "Gases/Ar\n(Pr ≈ 0,7)",
    color='navy',
    fontsize=10,
    ha='left', va='bottom'
)

ax.text(
    4e3, Nu_max_plot/2,
    "Óleos Viscosos\n(Pr ≈ 100)",
    color='darkred',
    fontsize=10,
    ha='left', va='bottom'
)

# ---------------------------
# 7. Colorbar de Pr
# ---------------------------
cbar = fig.colorbar(cf, ax=ax)
cbar.set_label(r"Número de Prandtl $Pr$ (escala log)")

plt.tight_layout()
plt.show()
