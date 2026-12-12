# Módulo 1 — Informe de Elección de Ruta, Problema y Protocolo Sin Fugas

## 1. Elección de ruta y fuente del entorno
* **Ruta seleccionada:** Aprendizaje por Refuerzo (RL) en control continuo.
* **Entorno:** `BipedalWalker-v3` (familia Box2D).
* **Fuente oficial:** Farama Foundation — Gymnasium (`https://gymnasium.farama.org/environments/box2d/bipedal_walker/`).
* **Licencia:** MIT License (código abierto, libre uso académico y comercial).
* **Dependencias de sistema requeridas:** `swig` (compilación de bindings C++ para `box2d-py`), `gcc-c++`, `python3-devel` y `ffmpeg` (codificación de vídeos de evaluación).

## 2. Planteamiento del problema y justificación técnica
El objetivo es entrenar un agente bípedo de dos piernas (cadera y rodilla articuladas en cada pierna) para avanzar de forma estable y energéticamente eficiente sobre un terreno generado procedimentalmente.

* **¿Por qué RL y no aprendizaje supervisado?** No existe un dataset estático etiquetado de pares `(estado, par_motor_optimo)` para cada configuración posible de terreno, y las decisiones son secuenciales: un par motor aplicado en el instante $t$ altera la inercia y estabilidad del torso en $t+1, \dots, t+k$ (asignación de crédito temporal).
* **¿Por qué algoritmos Actor-Crítico continuos (PPO / SAC) y no DQN?** A diferencia de Atari Pong (acciones discretas), `BipedalWalker-v3` posee un espacio de acción continuo $A \in [-1, 1]^4$. Discretizar 4 dimensiones continuas en $k$ niveles generaría $k^4$ acciones combinatorias, haciendo inviable DQN tabular o estándar. Algoritmos como **PPO** (*Proximal Policy Optimization*) y **SAC** (*Soft Actor-Critic*) parametrizan directamente distribuciones gaussianas continuas sobre los 4 motores.

## 3. Protocolo de partición sin fugas (*Data Leakage Prevention*)
Aunque en RL los datos se generan por interacción en línea, la generación procedural del terreno depende de la semilla pseudoaleatoria (`seed`). Para evitar sobreajuste a terrenos concretos y garantizar una evaluación honesta:

| Partición | Rango de Semillas | Uso estricto | Regla de aislamiento |
| :--- | :--- | :--- | :--- |
| **Train** | `0 .. 999` | Entrenamiento de pesos del agente y estadísticas de `VecNormalize`. | Nunca se usa para reportar métricas finales. |
| **Validation** | `2000 .. 2049` | Selección de hiperparámetros (Optuna) y *early stopping*. | No se utiliza para actualizar gradientes. |
| **Test (Hold-out)** | `1000 .. 1099` | Auditoría inicial (`audit_env.py`) y evaluación final de M3. | **Intocable**: ninguna decisión de arquitectura, reward shaping o hiperparámetros mira estas semillas hasta la evaluación final. |

## 4. Análisis formal del desbalance de eventos y decisiones de preprocesado
En la auditoría inicial sobre 100 episodios (`docs/M1_auditoria_raw.json`), la política aleatoria presenta un severo **desbalance de eventos terminales**:
* **75.0 % de caídas catastróficas** (`terminated` con penalización `-100.0`).
* **25.0 % de episodios agotados por tiempo** sin avanzar significativamente.
* **0.0 % de episodios resueltos** (umbral oficial $\ge 300.0$ puntos).

Para corregir esta asimetría numérica antes de entrenar las redes neuronales, se aplican **3 transformaciones justificadas** (verificables visualmente en `docs/M1_preprocesado.png`):
1. **Normalización online de observaciones (`VecNormalize(norm_obs=True)`):** Estandariza cada uno de los 24 sensores ($\mu=0, \sigma=1$ mediante media móvil) para evitar que variables con rango $[-5, 5]$ (velocidades) dominen frente a variables en $[0, 1]$ (contactos de pie y LiDAR).
2. **Normalización y recorte de recompensas (`VecNormalize(norm_reward=True, clip_reward=10.0)`):** Amortigua los picos negativos de `-100` tras una caída para evitar explosiones de gradiente en la red crítica (*Value Function*).
3. **Acotación estricta de acciones (`ClipAction`):** Garantiza que las muestras gaussianas de la política estocástica nunca excedan el rango físico $[-1.0, 1.0]$ de los actuadores Box2D.
