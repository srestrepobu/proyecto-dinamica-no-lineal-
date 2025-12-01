"""
Ajuste de curvas simple para el modelo FitzHugh-Nagumo
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit



def fitzhugh_nagumo(state, t, a, b, epsilon, I):
    """Ecuaciones de FitzHugh-Nagumo"""
    v, w = state
    dv_dt = v - (v**3)/3 - w + I
    dw_dt = epsilon * (v + a - b * w)
    return [dv_dt, dw_dt]



def modelo_para_ajuste(t, a, b, epsilon, I):
    """Función para curve_fit - retorna solo v"""
    estado_inicial = [0.0, 0.0]
    solucion = odeint(fitzhugh_nagumo, estado_inicial, t, args=(a, b, epsilon, I))
    return solucion[:, 0]  # Retorna solo v


# Parámetros verdaderos
a_real = 0.7
b_real = 0.8
epsilon_real = 0.08
I_real = 0.5

# Generar datos simulados
t = np.linspace(0, 100, 1000)
estado_inicial = [0.0, 0.0]
datos_reales = odeint(fitzhugh_nagumo, estado_inicial, t, 
                      args=(a_real, b_real, epsilon_real, I_real))


# Añadir ruido
np.random.seed(42)
v_con_ruido = datos_reales[:, 0] + np.random.normal(0, 0.05, len(t))


# Ajustar parámetros
valores_iniciales = [0.5, 0.5, 0.1, 0.3]  # Valores iniciales de a, b, epsilon, I
limites = ([0, 0, 0.001, -2], [2, 2, 0.5, 2])  # Límites de parámetros
params_ajustados, _ = curve_fit(modelo_para_ajuste, t, v_con_ruido, 
                                 p0=valores_iniciales, bounds=limites, maxfev=5000)
a_fit, b_fit, eps_fit, I_fit = params_ajustados


# Simular con parámetros ajustados
v_ajustado = modelo_para_ajuste(t, a_fit, b_fit, eps_fit, I_fit)

# Mostrar resultados
print("\nParámetros verdaderos vs ajustados:")
print(f"a:       {a_real:.4f} → {a_fit:.4f}")
print(f"b:       {b_real:.4f} → {b_fit:.4f}")
print(f"epsilon: {epsilon_real:.4f} → {eps_fit:.4f}")
print(f"I:       {I_real:.4f} → {I_fit:.4f}")


# Calcular R²
r2 = 1 - np.sum((v_con_ruido - v_ajustado)**2) / np.sum((v_con_ruido - np.mean(v_con_ruido))**2)
print(f"\nR² = {r2:.6f}")


# Calcular nullclines para los parámetros ajustados
v_range = np.linspace(-2.5, 2.5, 500)
# v-nullcline: dv/dt = 0 → w = v - v³/3 + I
w_nullcline_v = v_range - (v_range**3)/3 + I_fit
# w-nullcline: dw/dt = 0 → w = (v + a) / b
w_nullcline_w = (v_range + a_fit) / b_fit



# Obtener trayectoria completa (v, w) con parámetros ajustados
trayectoria_ajustada = odeint(fitzhugh_nagumo, estado_inicial, t, 
                               args=(a_fit, b_fit, eps_fit, I_fit))

                                               
# Calcular residuales
residuales = v_con_ruido - v_ajustado


# Graficar

plt.figure(figsize=(15, 10))
# Subplot 1: Serie temporal de v
#plt.subplot(2, 2, 1)
plt.plot(t, datos_reales[:, 0], 'b-', label='Datos verdaderos', linewidth=2,alpha=0.45)
plt.scatter(t[::10], v_con_ruido[::10], c='red', s=50, alpha=0.6, label='Datos con ruido')
plt.plot(t, v_ajustado, '--', label='Ajuste', linewidth=3)
plt.xlabel('Tiempo')
plt.ylabel('v (Voltaje)')
plt.title('Ajuste de la variable v')
plt.legend(loc='lower left', fontsize='11.5')
plt.grid(True, alpha=0.3)
plt.savefig('../Graphs/Serie temporal de v.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Serie temporal de v.png")
plt.show()


# Subplot 2: Plano de fase con nullclines
#plt.subplot(2, 2, 2)
plt.plot(v_range, w_nullcline_v, 'r-', linewidth=2, label='v-nullcline (dv/dt=0)')
plt.plot(v_range, w_nullcline_w, 'b-', linewidth=2, label='w-nullcline (dw/dt=0)')
plt.plot(trayectoria_ajustada[:, 0], trayectoria_ajustada[:, 1], 'g-', 
         linewidth=2, alpha=0.7, label='Trayectoria')
plt.plot(trayectoria_ajustada[0, 0], trayectoria_ajustada[0, 1], 'go', 
         markersize=10, label='Inicio')
plt.plot(trayectoria_ajustada[-1, 0], trayectoria_ajustada[-1, 1], 'ro', 
         markersize=10, label='Final')
plt.xlabel('V (Voltaje)')
plt.ylabel('W (Recuperación)')
plt.title('Plano de fase con nullclines')
plt.legend(fontsize=8,loc='upper right')
plt.grid(True, alpha=0.3)
#plt.xlim(-2.5, 2.5)
#plt.ylim(-1, 2)
plt.savefig('../Graphs/Plano de fase con nullclines.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Plano de fase con nullclines.png")
plt.show()


# Subplot 3: Comparación de parámetros
#plt.subplot(2, 2, 3)
param_names = ['a', 'b', 'ε', 'I']
verdaderos = [a_real, b_real, epsilon_real, I_real]
ajustados = [a_fit, b_fit, eps_fit, I_fit]
x = np.arange(len(param_names))
width = 0.35
plt.bar(x - width/2, verdaderos, width, label='Verdaderos', alpha=0.7)
plt.bar(x + width/2, ajustados, width, label='Ajustados', alpha=0.7)
plt.xlabel('Parámetros')
plt.ylabel('Valor')
plt.title('Comparación de parámetros')
plt.xticks(x, param_names)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('../Graphs/Comparación de parámetros.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Comparación de parámetros.png")
plt.show()


# Subplot 4: Residuales
#plt.subplot(2, 2, 4)
plt.scatter(t, residuales, c='purple', s=20, alpha=0.6)
plt.axhline(y=0, color='black', linestyle='--', linewidth=1.5, label='Residual = 0')
plt.axhline(y=np.mean(residuales), color='red', linestyle='-', linewidth=1.5, 
            label=f'Media = {np.mean(residuales):.4f}')
plt.fill_between(t, -2*np.std(residuales), 2*np.std(residuales), 
                 alpha=0.2, color='gray', label='±2σ')
plt.xlabel('Tiempo')
plt.ylabel('Residuales (Datos - Ajuste)')
plt.title(f'Análisis de Residuales (σ = {np.std(residuales):.4f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../Graphs/Residuales.png', dpi=300, bbox_inches='tight')
print("\nGráfica guardada: Residuales.png")
plt.show()
