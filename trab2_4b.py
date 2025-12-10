import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------
# 1. Propriedades do fluido (água ~100 °C)
# -----------------------------------------
rho = 957.9        # [kg/m³]
mu  = 0.0002838    # [Pa·s]
nu  = mu / rho     # [m²/s]

# propriedades térmicas (valores típicos)
k  = 0.68          # W/m/K
cp = 4210          # J/kg/K
alpha = k / (rho * cp)      # difusividade térmica [m²/s]

# número de Prandtl (ajuste aqui se quiser outro regime)
Pr = nu / alpha    # ou simplesmente defina: Pr = 0.7, 1.0 ou 100.0
print(f"Prandtl aproximado: Pr ≈ {Pr:.2f}")

# -----------------------------------------
# 2. Domínio em x
# -----------------------------------------
L = 2.0            # comprimento da placa [m]
nx, ny = 300, 200
x = np.linspace(1e-4, L, nx)   # evita x=0 para não ter Re_x = 0

# -----------------------------------------
# 3. Três velocidades (3 regimes de Re_x)
# -----------------------------------------
U_list   = [0.01, 0.10, 1.0]   # m/s -> Re pequeno, médio, grande
U_labels = [r"$U_\infty = 0{,}01$ m/s",
            r"$U_\infty = 0{,}10$ m/s",
            r"$U_\infty = 1{,}0$ m/s"]

# -----------------------------------------
# 4. Expressões para as camadas limite
# -----------------------------------------
def delta_v_of_x(x, U_inf):
    # camada limite de velocidade (Blasius aproximado)
    return 5.0 * np.sqrt(nu * x / U_inf)

def delta_T_of_x(x, U_inf, Pr):
    # camada limite térmica: δ_T = δ_v * Pr^(-1/3)
    return delta_v_of_x(x, U_inf) * Pr**(-1.0/3.0)

# -----------------------------------------
# 5. Temperaturas de referência (arbitrárias, só pra visualizar)
# -----------------------------------------
T_inf = 20.0   # temperatura fora da camada térmica [°C]
T_w   = 80.0   # temperatura da parede [°C]

# -----------------------------------------
# 6. Figura com 3 subplots (um para cada U_inf)
# -----------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)

for ax, U_inf, lab in zip(axes, U_list, U_labels):

    # Reynolds no fim da placa
    Re_L = U_inf * L / nu

    # camadas limite de velocidade e térmica
    delta_v = delta_v_of_x(x, U_inf)
    delta_T = delta_T_of_x(x, U_inf, Pr)

    # domínio em y ADAPTADO para cada caso (3x a camada de velocidade)
    y_max = 3.0 * np.max(delta_v)
    y = np.linspace(0.0, y_max, ny)
    X, Y = np.meshgrid(x, y)

    # -----------------------------------------
    # 6.1. Campo de temperatura T(x,y)
    # perfil linear dentro da camada térmica, T_inf fora
    # -----------------------------------------
    T_field = np.full_like(X, T_inf, dtype=float)

    for i, xi in enumerate(x):
        dT_i = delta_T[i]
        if dT_i <= 0:
            continue
        inside = Y[:, i] <= dT_i      # dentro de δ_T(x)
        eta_T = Y[inside, i] / dT_i
        # T decresce linearmente de T_w na parede até T_inf em y = δ_T
        T_field[inside, i] = T_w - (T_w - T_inf) * eta_T

    # -----------------------------------------
    # 6.2. Campo de velocidade u(x,y), para desenhar perfis
    # -----------------------------------------
    U_field = np.zeros_like(X)
    for i, xi in enumerate(x):
        dv = delta_v[i]
        if dv <= 0:
            U_field[:, i] = U_inf
            continue
        eta = Y[:, i] / dv
        profile = 2.0 * eta - eta**2          # 0 na parede, 1 em y = δ_v
        profile = np.clip(profile, 0.0, 1.0)
        U_field[:, i] = U_inf * profile

    # -----------------------------------------
    # 6.3. Plot: colormap de T + δ_v(x), δ_T(x) e perfis de u
    # -----------------------------------------
    # colormap de temperatura
    pcm = ax.pcolormesh(
        X, 1e3 * Y, T_field,
        shading='auto', cmap='plasma'
    )

    # camada de velocidade δ_v(x)
    ax.plot(x, 1e3 * delta_v, 'c--', linewidth=2.0,
            label=r'$\delta_v(x)$')

    # camada térmica δ_T(x)
    ax.plot(x, 1e3 * delta_T, color='lime', linewidth=2.0,
            label=r'$\delta_T(x)$')

    # perfis de velocidade em 3 posições (evitar sobreposição)
    x_samples = [0.3, 0.9, 1.5]
    profile_width = 0.35

    for x0 in x_samples:
        i0 = np.argmin(np.abs(x - x0))
        dv0 = delta_v[i0]
        if dv0 <= 0:
            continue

        # perfil de 0 até δ_v(x0)
        y_line = np.linspace(0.0, dv0, 80)
        eta_line = y_line / dv0
        u_line = U_inf * np.clip(2.0 * eta_line - eta_line**2, 0.0, 1.0)
        u_norm = u_line / np.max(u_line)
        x_profile = x0 + u_norm * profile_width

        # curva do perfil
        ax.plot(x_profile, 1e3 * y_line, color='white' , linewidth=1.5)

        # setas ao longo do perfil
        idx = np.linspace(0, len(y_line) - 1, 4, dtype=int)
        for j in idx:
            yj_mm = 1e3 * y_line[j]
            xs = x0
            xe = x_profile[j]
            ax.annotate(
                '',
                xy=(xe, yj_mm), xytext=(xs, yj_mm),
                arrowprops=dict(arrowstyle='->', lw=0.8, color='white')
            )

    ax.set_title(f"{lab}\n$Re_L \\approx {Re_L:,.0f}$", fontsize=10)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (mm)")
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right', fontsize=8)

# -----------------------------------------
# 7. Barra de cor à direita (temperatura)
# -----------------------------------------
# Colorbar horizontal abaixo dos gráficos
cbar = fig.colorbar(
    pcm, ax=axes.ravel().tolist(),
    orientation='horizontal',
    fraction=0.05, pad=0.12
)
cbar.set_label("Temperatura T(x,y) [°C]")

fig.suptitle(
    "Camadas limite em placa plana\n"
    "Colormap de T(x,y), δ_v(x), δ_T(x) e perfis de u(x,y)",
    fontsize=12
)

plt.tight_layout(rect=[0, 0, 0.96, 0.93])
plt.subplots_adjust(top=0.88, bottom=0.22)

plt.show()
