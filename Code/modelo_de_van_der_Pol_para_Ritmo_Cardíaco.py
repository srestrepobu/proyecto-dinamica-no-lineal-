import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks


# ============================================================
# PARÁMETROS FISIOLÓGICOS
# ============================================================
# Parámetros del oscilador
mu = 0.5           # No linealidad (0.3-1.0 para ritmo normal)
heart_rate = 70    # Latidos por minuto (60-100 normal)
# Calcular frecuencia angular
omega = 2 * np.pi * heart_rate / 60  # rad/s



# Condiciones iniciales
V0 = 0.1   # Potencial inicial
I0 = 0.0   # Corriente inicial
# ============================================================
# MODELO DEL RITMO CARDÍACO
# ============================================================
def heart_rhythm_model(t, state):
    """
    Modelo de van der Pol para el ritmo cardíaco.
    
    Simula el nodo sinoauricular (marcapasos natural) que genera
    oscilaciones periódicas del potencial de membrana.
    
    Args:
        t: Tiempo (s)
        state: [V, I] potencial y corriente
        
    Returns:
        [dV/dt, dI/dt]
    """
    V, I = state
    
    dVdt = omega * I
    dIdt = omega * (mu * (1 - V**2) * I - V)
    
    return [dVdt, dIdt]
# ============================================================
# SIMULACIÓN
# ============================================================
print("=" * 70)
print("MODELO DE RITMO CARDÍACO (van der Pol)")
print("=" * 70)
print(f"\nParámetros fisiológicos:")
print(f"  Frecuencia cardíaca: {heart_rate} latidos/min")
print(f"  Período: {60/heart_rate:.3f} s/latido")
print(f"  μ (no linealidad): {mu}")
print(f"  ω (frecuencia angular): {omega:.3f} rad/s")


# Simular 10 segundos de ritmo cardíaco
t_max = 10.0
n_points = 2000
state0 = [V0, I0]
t_span = (0, t_max)
t_eval = np.linspace(0, t_max, n_points)

sol = solve_ivp(
    heart_rhythm_model,
    t_span,
    state0,
    t_eval=t_eval,
    method='LSODA',
    rtol=1e-8,
    atol=1e-10
)
V = sol.y[0]  # Potencial (similar a ECG)
I = sol.y[1]  # Corriente
t = sol.t


# Detectar latidos (picos en V)
peaks, properties = find_peaks(V, height=0, distance=int(0.5 * n_points / t_max))
n_beats = len(peaks)
measured_hr = n_beats / t_max * 60


print(f"\nResultados de la simulación:")
print(f"  Latidos detectados: {n_beats}")
print(f"  Frecuencia medida: {measured_hr:.1f} latidos/min")
print(f"  Amplitud del potencial: {np.max(V) - np.min(V):.3f}")



# ============================================================
# VISUALIZACIÓN 1: ECG SIMULADO
# ============================================================
fig1, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(t, V, linewidth=2, color='#E63946', alpha=0.9)
ax1.plot(t[peaks], V[peaks], 'go', markersize=8, label='Latidos (picos R)')
ax1.set_title("Electrocardiograma Simulado (ECG)", fontsize=14, fontweight='bold')
ax1.set_xlabel("Tiempo (s)", fontsize=12)
ax1.set_ylabel("Potencial de membrana (normalizado)", fontsize=12)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(fontsize=10)
ax1.axhline(y=0, color='black', linewidth=0.8, alpha=0.3)
plt.tight_layout()
plt.savefig('../Graphs/ECG Simulado.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: ECG Simulado.png")
plt.show()



# ============================================================
# VISUALIZACIÓN 2: ZOOM EN UN LATIDO
# ============================================================
fig2, ax2 = plt.subplots(figsize=(10, 5))
if len(peaks) >= 2:
    idx_start = peaks[0] - 50
    idx_end = peaks[1] + 50
    idx_start = max(0, idx_start)
    idx_end = min(len(t), idx_end)
    
    ax2.plot(t[idx_start:idx_end], V[idx_start:idx_end], 
            linewidth=3, color='#E63946', alpha=0.9)
    ax2.plot(t[peaks[0]], V[peaks[0]], 'go', markersize=12, label='Pico R')
    
ax2.set_title("Detalle de un Latido Individual", fontsize=14, fontweight='bold')
ax2.set_xlabel("Tiempo (s)", fontsize=12)
ax2.set_ylabel("Potencial (normalizado)", fontsize=12)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(fontsize=10)
plt.tight_layout()
plt.savefig('../Graphs/Zoom en un latido.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Zoom en un latido.png")
plt.show()



# ============================================================
# VISUALIZACIÓN 3: RETRATO DE FASE
# ============================================================
fig3, ax3 = plt.subplots(figsize=(9, 7))
ax3.plot(V, I, linewidth=2.5, color='#457B9D', alpha=0.8)
ax3.plot(V[0], I[0], 'go', markersize=12, label='Inicio')
ax3.plot(V[-1], I[-1], 'ro', markersize=12, label='Final')
ax3.set_title("Retrato de Fase (Ciclo Cardíaco)", fontsize=14, fontweight='bold')
ax3.set_xlabel("V (potencial)", fontsize=12)
ax3.set_ylabel("I (corriente)", fontsize=12)
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.legend(fontsize=10)
ax3.axhline(y=0, color='black', linewidth=0.8, alpha=0.3)
ax3.axvline(x=0, color='black', linewidth=0.8, alpha=0.3)
plt.tight_layout()
plt.savefig('../Graphs/Retrato de fase.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Retrato de fase.png")
plt.show()



# ============================================================
# VISUALIZACIÓN 4: CAMPO VECTORIAL
# ============================================================
fig4, ax4 = plt.subplots(figsize=(10, 8))
# Crear malla para el campo vectorial
V_range = np.linspace(-2.5, 2.5, 20)
I_range = np.linspace(-3, 3, 20)
V_mesh, I_mesh = np.meshgrid(V_range, I_range)
# Calcular campo vectorial
dV = omega * I_mesh
dI = omega * (mu * (1 - V_mesh**2) * I_mesh - V_mesh)
# Magnitud del campo
M = np.sqrt(dV**2 + dI**2)
# Normalizar vectores para mejor visualización
dV_norm = dV / (M + 1e-10)
dI_norm = dI / (M + 1e-10)
# Dibujar campo vectorial
ax4.quiver(V_mesh, I_mesh, dV_norm, dI_norm, M, 
          cmap='coolwarm', alpha=0.6, scale=25)
# Superponer trayectoria del ciclo cardíaco
ax4.plot(V, I, linewidth=3, color='white', alpha=0.9, zorder=5)
ax4.plot(V, I, linewidth=2, color='#2E86AB', alpha=0.8, 
        label='Ciclo límite', zorder=6)
ax4.plot(V[0], I[0], 'go', markersize=12, label='Inicio', zorder=7)
ax4.set_title(f"Campo Vectorial del Ritmo Cardíaco (mu={mu}, HR={heart_rate} bpm)", 
            fontsize=14, fontweight='bold')
ax4.set_xlabel("V (potencial)", fontsize=12)
ax4.set_ylabel("I (corriente)", fontsize=12)
ax4.grid(True, alpha=0.3, linestyle='--')
ax4.legend(fontsize=11)
ax4.axhline(y=0, color='black', linewidth=1, linestyle='-', alpha=0.5)
ax4.axvline(x=0, color='black', linewidth=1, linestyle='-', alpha=0.5)
plt.tight_layout()
plt.savefig('../Graphs/Campo vectorial.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Campo vectorial.png")
plt.show()


# ============================================================
# VISUALIZACIÓN 5: VARIABILIDAD DEL RITMO (HRV)
# ============================================================
fig5, ax5 = plt.subplots(figsize=(10, 5))
if len(peaks) > 1:
    rr_intervals = np.diff(t[peaks])
    rr_ms = rr_intervals * 1000
    
    ax5.plot(range(1, len(rr_ms) + 1), rr_ms, 'o-', 
            linewidth=2, markersize=8, color='#F4A261', alpha=0.8)
    ax5.axhline(y=np.mean(rr_ms), color='red', linewidth=2, 
               linestyle='--', label=f'Media: {np.mean(rr_ms):.1f} ms')
    
ax5.set_title("Variabilidad del Ritmo Cardíaco (HRV)", fontsize=14, fontweight='bold')
ax5.set_xlabel("Número de latido", fontsize=12)
ax5.set_ylabel("Intervalo RR (ms)", fontsize=12)
ax5.grid(True, alpha=0.3, linestyle='--')
ax5.legend(fontsize=10)
plt.tight_layout()
plt.savefig('../Graphs/Variabilidad del ritmo.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Variabilidad del ritmo.png")
plt.show()


# ============================================================
# VISUALIZACIÓN 6: COMPARACIÓN DE FRECUENCIAS
# ============================================================
fig6, ax6 = plt.subplots(figsize=(12, 5))
heart_rates_comp = [60, 80, 100]
colors = ['#2E86AB', '#A23B72', '#F18F01']
labels = ['Bradicardia (60 bpm)', 'Normal (80 bpm)', 'Taquicardia (100 bpm)']
for hr, color, label in zip(heart_rates_comp, colors, labels):
    omega_temp = 2 * np.pi * hr / 60
    
    def heart_temp(t, state):
        V, I = state
        return [omega_temp * I, omega_temp * (mu * (1 - V**2) * I - V)]
    
    sol_temp = solve_ivp(
        heart_temp,
        (0, 3),
        [0.1, 0.0],
        t_eval=np.linspace(0, 3, 600),
        method='LSODA'
    )
    
    ax6.plot(sol_temp.t, sol_temp.y[0], linewidth=2.5, 
            color=color, alpha=0.8, label=label)
ax6.set_title("Comparación de Frecuencias Cardíacas", fontsize=14, fontweight='bold')
ax6.set_xlabel("Tiempo (s)", fontsize=12)
ax6.set_ylabel("Potencial (normalizado)", fontsize=12)
ax6.grid(True, alpha=0.3, linestyle='--')
ax6.legend(fontsize=10)
ax6.set_xlim(0, 3)
plt.tight_layout()
plt.savefig('../Graphs/Comparación de frecuencias.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Comparación de frecuencias.png")
plt.show()


# ============================================================
# VISUALIZACIÓN 7: EFECTO DE MU
# ============================================================
fig7, ax7 = plt.subplots(figsize=(12, 5))
mu_values = [0.3, 0.5, 1.0]
colors_mu = ['#2E86AB', '#A23B72', '#F18F01']
labels_mu = ['mu=0.3 (suave)', 'mu=0.5 (normal)', 'mu=1.0 (abrupto)']
for mu_temp, color, label in zip(mu_values, colors_mu, labels_mu):
    def heart_mu(t, state):
        V, I = state
        return [omega * I, omega * (mu_temp * (1 - V**2) * I - V)]
    
    sol_mu = solve_ivp(
        heart_mu,
        (0, 2),
        [0.1, 0.0],
        t_eval=np.linspace(0, 2, 400),
        method='LSODA'
    )
    
    ax7.plot(sol_mu.t, sol_mu.y[0], linewidth=2.5, 
            color=color, alpha=0.8, label=label)
ax7.set_title("Efecto de mu en la Forma del Latido", fontsize=14, fontweight='bold')
ax7.set_xlabel("Tiempo (s)", fontsize=12)
ax7.set_ylabel("Potencial (normalizado)", fontsize=12)
ax7.grid(True, alpha=0.3, linestyle='--')
ax7.legend(fontsize=10)
ax7.set_xlim(0, 2)
plt.tight_layout()
plt.savefig('../Graphs/Efecto de mu.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Efecto de mu.png")
plt.show()


# ============================================================
# ANÁLISIS CLÍNICO
# ============================================================
print("\n" + "=" * 70)
print("ANALISIS CLINICO")
print("=" * 70)
if len(peaks) > 1:
    rr_intervals = np.diff(t[peaks]) * 1000
    
    print(f"\nVariabilidad del ritmo cardiaco (HRV):")
    print(f"  Intervalo RR medio: {np.mean(rr_intervals):.2f} ms")
    print(f"  Desviacion estandar: {np.std(rr_intervals):.2f} ms")
    print(f"  Rango: [{np.min(rr_intervals):.2f}, {np.max(rr_intervals):.2f}] ms")
    
    # Clasificación clínica
    print(f"\nClasificacion:")
    if measured_hr < 60:
        print(f"  BRADICARDIA ({measured_hr:.1f} bpm < 60 bpm)")
    elif measured_hr > 100:
        print(f"  TAQUICARDIA ({measured_hr:.1f} bpm > 100 bpm)")
    else:
        print(f"  RITMO NORMAL ({measured_hr:.1f} bpm)")
print("\n" + "=" * 70)
print("Simulacion completada!")
print("=" * 70)