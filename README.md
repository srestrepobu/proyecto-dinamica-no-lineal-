# Dinámica No Lineal en Sistemas Biológicos  
### Samuel Restrepo Buriticá – Universidad Nacional de Colombia

Este repositorio contiene la implementación computacional de tres proyectos:

---

## 1. Modelo de FitzHugh–Nagumo
Incluye:
- Resolución numérica del sistema de EDOs
- Generación de datos simulados con ruido
- Ajuste de parámetros mediante `curve_fit`
- Plano de fase, nullclines y residuales

Código en: `FitzHugh_Nagumo/`

---

## 2. Modelo de Van der Pol aplicado al ritmo cardíaco
Incluye:
- Simulación del oscilador VdP
- Estimación de la frecuencia cardíaca usando `find_peaks`
- Análisis de HRV y variación del parámetro μ
- Campo vectorial y retrato de fase

Código en: `Van_der_Pol/`

---

## 3. Reproducción de figuras del artículo eLife (2025)
Artículo:  
**"Transplantation of exogenous mitochondria mitigates myocardial dysfunction after cardiac arrest"**

Incluye:
- ANOVA + Tukey HSD para actividad del Complejo IV
- Análisis de EF% por tiempo utilizando DataFrame en formato long
- Reconstrucción de curvas de supervivencia Kaplan-Meier
- Pruebas log-rank

Código en: `Analisis_Mitochondria/`

---

## 📁 Estructura del repositorio

