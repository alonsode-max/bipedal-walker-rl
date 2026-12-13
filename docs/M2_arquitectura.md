# Módulo 2 — Diseño del Sistema de Deep Learning, Baselines y Comparativa PPO vs. SAC

## 1. Ritual: Problema → Tarea → Métrica
* **Problema:** Locomoción bípeda autónoma sobre terreno irregular sin referencias de trayectoria pregrabadas.
* **Tarea:** Control continuo en tiempo discreto ($\pi_\theta(a_t | s_t)$ con $s_t \in \mathbb{R}^{24}$ y $a_t \in [-1, 1]^4$).
* **Métrica primaria:** **Retorno medio episódico ($\bar{G}$)** evaluado determinísticamente sobre 20 episodios inéditos de validación (`seeds 2000..2019`) y 100 de test (`seeds 1000..1099`). Umbral de resolución oficial de Gymnasium: **$\bar{G} \ge 300.0$**.
* **Métrica secundaria:** **Tasa de supervivencia (%)** (porcentaje de episodios completados sin caída `-100`) y **eficiencia energética** (retorno por paso).

## 2. Decisiones propias de arquitectura e hiperparámetros
En lugar de utilizar un `.learn()` por defecto de tutorial, se han tomado cuatro decisiones justificadas para control físico en Box2D:
1. **Activación `Tanh` en Actor-Crítico PPO (`[256, 256]`):** En control continuo de motores, las activaciones suaves y acotadas (`Tanh`) evitan saturaciones bruscas en los pares articulares frente a `ReLU`, produciendo marchas más estables (siguiendo las recomendaciones empíricas de Andrychowicz et al. para locomoción continua).
2. **Entorno vectorizado (`SubprocVecEnv` con `n_envs=8`):** Descorrelaciona las transiciones recogidas en cada *rollout* ($8 \times 2048 = 16\,384$ pasos por actualización) y aprovecha los núcleos físicos del procesador Ryzen 7000.
3. **Coeficiente de entropía moderado (`ent_coef=0.001`):** Mantiene exploración en las primeras etapas para evitar quedarse atascado en óptimos locales (como avanzar arrastrando una rodilla) sin degradar la precisión al final.
4. **Duelo de paradigmas (On-Policy PPO vs. Off-Policy SAC):** Se contrasta PPO (gradiente de política con *clipping* proximal) frente a **SAC** (*Soft Actor-Critic* con *Replay Buffer* de 300k transiciones y ajuste automático de temperatura $\alpha$), demostrando el compromiso entre estabilidad de PPO y eficiencia muestral de SAC.
