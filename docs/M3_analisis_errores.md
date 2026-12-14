# Módulo 3 — Evaluación en Test, Análisis de Fallos y XAI

## 1. Evaluación comparativa sobre Test Intocable (`seeds 1000..1049`, $N=50$)

| Modelo | Retorno Medio ($\pm$ Std) | Mín / Máx | Supervivencia (%) | Longitud Media |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Aleatoria** | $-103.44 \pm 18.20$ | $-155.37$ / $-72.59$ | $28.0\%$ | $528.5$ pasos |
| **Baseline Heurística** | $-111.58 \pm 0.05$ | $-111.66$ / $-111.51$ | $0.0\%$ | $42.0$ pasos |
| **SAC (`seed 42`)** | $-37.25 \pm 19.05$ | $-58.58$ / $-12.11$ | $100.0\%$ | $1600.0$ pasos |
| **PPO Best (`seed 123`)** | **$275.87 \pm 51.39$** | **$78.13$ / $294.77$** | **$92.0\%$** | **$1432.9$ pasos** |

### Lectura crítica de resultados
1. **Salto frente a baselines:** `PPO Best (seed 123)` mejora en **+379.31 puntos** respecto a la política aleatoria y alcanza los **294.77 puntos** en sus mejores episodios, superando el 92% de los terrenos sin caer.
2. **Trade-off estabilidad vs. avance (SAC vs. PPO):** `SAC` logra un $100\%$ de supervivencia agotando los $1600$ pasos sin caer, pero adopta una estrategia ultraconservadora (mantenerse erguido sin avanzar, pagando solo el coste motor acumulado $\approx -37.25$), debido a la inestabilidad de `VecNormalize(norm_reward=True)` sobre un *Replay Buffer off-policy*.

---

## 2. Diagnóstico físico de la marcha y análisis de 3 fallos reales

### Fenómeno descubierto: Óptimo local de marcha arrodillada (*Knee-Scooting Gait*)
Al inspeccionar visualmente los replays en `artifacts/fallos/` y las trazas de `docs/M3_trazas_y_fallos.png`, se observa que `PPO Best` convergió a una locomoción asimétrica en la que **flexiona una rodilla apoyándola cerca del suelo para bajar su centro de masas mientras se impulsa con la pierna contraria**. Esta estrategia maximiza la recompensa en terreno llano, pero falla en los **4 episodios de test donde el robot cae ($8\%$ restante)**.

### Detalle de los 3 fallos reales analizados

1. **Fallo #1 — Tropiezo en escalón pronunciado (`seed 1001`, Retorno: `78.13`, Paso: `963`):**
   * **Evidencia visual y sensorial:** `artifacts/fallos/fallo_1_seed1001.gif`. En el paso 963, los sensores LiDAR frontales detectan un obstáculo cercano (`lidar_frontal_min = 0.181`).
   * **Causa física:** Al llevar la rodilla delantera baja (marcha arrodillada), el pie delantero no alcanza la altura suficiente para salvar el escalón, enganchándose y provocando un vuelco brusco hacia atrás (`hull_angle_final = -2.343 rad`).

2. **Fallo #2 — Pérdida de tracción en rampa descendente/irregular (`seed 1046`, Retorno: `79.19`, Paso: `965`):**
   * **Evidencia visual y sensorial:** `artifacts/fallos/fallo_2_seed1046.gif`. Velocidad horizontal elevada (`vel_x_final = 0.398`) justo antes del impacto con un desnivel cercano (`lidar_frontal_min = 0.160`).
   * **Causa física:** El impulso excesivo de la pierna trasera desestabiliza el torso hacia atrás (`hull_angle_final = -0.555 rad`), superando el margen de recuperación del par de cadera.

3. **Fallo #3 — Bloqueo cinemático y caída tardía (`seed 1018`, Retorno: `124.68`, Paso: `1188`):**
   * **Evidencia visual y sensorial:** `artifacts/fallos/fallo_3_seed1018.gif`. El robot avanza más de dos tercios del recorrido, pero su velocidad cae casi a cero (`vel_x_final = 0.094`) frente a un cambio de pendiente (`lidar_frontal_min = 0.226`).
   * **Causa física:** Sin inercia horizontal, la postura agachada pierde sustentación y el torso bascula hacia atrás (`hull_angle_final = -1.455 rad`).

---

## 3. Interpretabilidad XAI: Perturbación de Sensores y Trazas de Política

Al inyectar ruido gaussiano ($\mathcal{N}(0, 0.5)$) por grupos funcionales de sensores sobre 15 episodios de test (`artifacts/M3_evaluacion_test.json`):

| Grupo de Sensores Perturbado | Retorno Medio | Variación vs. Base (`276.36`) | Interpretación XAI |
| :--- | :--- | :--- | :--- |
| **Sin ruido (Base)** | $276.36$ | $0.00$ | Referencia determinista limpia. |
| **Torso (ángulo y vel. angular)** | **$239.23$** | **$-37.13$ (Crítico)** | **Sensor dominante:** la política regula el impulso exclusivamente a partir de la inclinación del casco. |
| **Articulaciones (caderas/rodillas)** | $262.69$ | $-13.67$ | Sensibilidad moderada; la propriocepción coordina el ciclo de impulso. |
| **Velocidad lineal ($v_x, v_y$)** | $264.72$ | $-11.64$ | Afecta al ritmo de zancada pero no provoca caídas inmediatas. |
| **Sensores LiDAR terreno (10 haces)** | $268.59$ | $-7.77$ | **Baja atención al terreno:** explica por qué el robot no eleva la rodilla ante escalones en los fallos #1 y #2. |
| **Contactos pies con suelo** | $288.60$ | $+12.24$ | **Spurious cue / ignorado:** al apoyar la rodilla en lugar de alternar pasos erguidos, el sensor binario de planta del pie no gobierna la marcha. |
