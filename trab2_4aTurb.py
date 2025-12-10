import numpy as np
import matplotlib.pyplot as plt

# =========================================
# 1. Parâmetros do escoamento
# =========================================
L = 1.0
U_inf = 10.0
nu = 1.5e-5

Re_crit = 5e5  # transição antecipada
turb_boost = 1.2  # ampliador da camada turbulenta

Pr_values = [0.7, 1.0, 100.0]
titles = {
    0.7: "Gases / Ar (Pr = 0,7)",
    1.0: "Fluido ideal / Água (Pr = 1,0)",
    100.: "Óleos pesados (Pr = 100)"
}

# =========================================
# 2. Malha x
# =========================================
nx = 600
x = np.linspace(1e-6, L, nx)
x_star = x / L
Re_x = U_inf * x / nu

# =========================================
# 3. δ laminar / turbulento
# =========================================
delta_lam = 5.0 * x / np.sqrt(Re_x)
delta_turb_raw = 0.37 * x / (Re_x ** 0.2)

x_crit = Re_crit * nu / U_inf
x_star_crit = x_crit / L

delta_lam_crit = 5.0 * x_crit / np.sqrt(Re_crit)
delta_turb_crit = 0.37 * x_crit / (Re_crit ** 0.2)
factor_match = delta_lam_crit / delta_turb_crit

delta_turb = factor_match * delta_turb_raw * turb_boost

delta = np.where(Re_x <= Re_crit, delta_lam, delta_turb)
delta_max = delta.max()

# =========================================
# 4. Malha y
# =========================================
ny = 200
y = np.linspace(0, 1.3 * delta_max, ny)
X, Y = np.meshgrid(x, y)

# =========================================
# 5. Campo de temperatura
# =========================================
T_wall = 80.0
T_inf = 20.0


def temp_profile(yv, dT):
    Tline = np.full_like(yv, T_inf)
    inside = yv <= dT
    eta = yv[inside] / dT
    Tline[inside] = T_wall - (T_wall - T_inf) * eta
    return Tline


# =========================================
# 6. Criar figura 1×3
# =========================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

# =========================================
# 7. Loop para cada Prandtl
# =========================================
for col, Pr in enumerate(Pr_values):

    ax = axes[col]

    delta_T = delta * Pr ** (-1 / 3)
    delta_mm = 1000 * delta
    delta_T_mm = 1000 * delta_T

    # ---- T(x,y) para este Pr ----
    T = np.zeros_like(X)
    for i in range(nx):
        T[:, i] = temp_profile(Y[:, i], delta_T[i])

    # colormap
    pcm = ax.pcolormesh(
        X, 1000 * Y, T,
        shading='auto',
        cmap='plasma',
        vmin=T_inf, vmax=T_wall
    )

    # regiões laminar / turbulenta
    ax.axvspan(0.0, x_star_crit, facecolor="white", alpha=0.35)
    ax.axvspan(x_star_crit, 1.0, facecolor="#d0e7ff", alpha=0.35)

    # ---- curvas δ e δ_t COM LABEL para legenda ----
    h_delta, = ax.plot(
        x_star, delta_mm,
        color='black', linewidth=2.2,
        label=r'$\delta$ (Hidrodinâmica)'
    )
    h_deltaT, = ax.plot(
        x_star, delta_T_mm,
        color='yellow', linestyle='--', linewidth=2.2,
        label=r'$\delta_t$ (Térmica)'
    )

    # linha de transição
    ax.axvline(x_star_crit, color='red', linestyle=':', linewidth=2)
    ax.text(x_star_crit, 1.05 * delta_mm.max(),
            "Início\nTurbulento", ha="right", va="bottom", color="red")

    # aparência básica
    ax.set_title(titles[Pr])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, delta_mm.max() * 1.25)
    ax.grid(True, linestyle='--', alpha=0.5)

    if col == 0:
        ax.set_ylabel("Espessura [mm]")
    ax.set_xlabel("x/L")

    # eixo superior Re_x
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    xticks_star = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    xticks_x = xticks_star * L
    xticks_Re = U_inf * xticks_x / nu
    ax_top.set_xticks(xticks_star)
    ax_top.set_xticklabels([f"{Re:,.0f}" for Re in xticks_Re])
    ax_top.set_xlabel("Re_x")

    # ---- legenda só no 1º gráfico (estilo da imagem que você mandou) ----
    if col == 0:
        leg = ax.legend(loc='upper left', fontsize=10, frameon=True)
        frame = leg.get_frame()
        frame.set_facecolor('white')
        frame.set_edgecolor('lightgray')
        frame.set_linewidth(1.0)

# =========================================
# 8. Colorbar único à direita
# =========================================
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])  # x, y, w, h
cbar = fig.colorbar(pcm, cax=cbar_ax)
cbar.set_label("Temperatura [°C]")

plt.subplots_adjust(bottom=0.12, right=0.88)
plt.show()
