# Módulo 1 — Auditoría del entorno `BipedalWalker-v3`

Documento de **referencia** que describe el script `src/audit_env.py` y los
resultados crudos de la auditoría recogidos en `docs/M1_auditoria_raw.json`,
contrastados con la documentación oficial de Gymnasium.

## Ficha estructurada del entorno

| Parámetro / Métrica | Valor | Tipo / Rango | Significado en el control continuo |
| :--- | :--- | :--- | :--- |
| Identificador (`env_id`) | `BipedalWalker-v3` | Entorno Box2D registrado en Gymnasium | Robot bípedo de dos piernas que debe avanzar sobre un terreno llano mediante control continuo. |
| Espacio de observación | `Box(shape=(24,), dtype=float32)` | 24 dimensiones continuas | Estado físico completo del robot: casco, velocidades, articulaciones, contactos y sensores LiDAR. |
| Espacio de acción | `Box(-1.0, 1.0, (4,), dtype=float32)` | 4 acciones continuas en `[-1, 1]` | Par de torsión normalizado para cadera y rodilla de cada pierna. |
| Regla de semillas | `seed = 1000 + i`, con `i = 0..99` | Enteros `1000..1099` | Cada episodio de la auditoría usa una semilla distinta y reproducible. |

## Descripción del script `src/audit_env.py`

El script ejecuta una auditoría de línea base del entorno con una **política
aleatoria** (`env.action_space.sample()`) y resume sus propiedades y su
comportamiento estadístico. La función principal es:

```python
auditar_entorno(env_id="BipedalWalker-v3", n_episodios=100, seed_base=1000) -> dict
```

### Parámetros de ejecución

| Parámetro / Métrica | Valor | Tipo / Rango | Significado en el control continuo |
| :--- | :--- | :--- | :--- |
| `env_id` | `"BipedalWalker-v3"` | `str` | Entorno a auditar; determina física, espacios y recompensa. |
| `n_episodios` | `100` | Entero `>= 1` | Número de episodios muestreados con política aleatoria. |
| `seed_base` | `1000` | Entero | Semilla inicial; el episodio `i` usa `seed_base + i`. |

### Flujo de ejecución

1. Crea el entorno con `gym.make(env_id)` y extrae los metadatos de los espacios
   de observación y de acción (`shape`, `dtype`, cotas).
2. Para cada episodio `i`:
   - Reinicia con `env.reset(seed=seed_base + i)` y siembra también el espacio
     de acciones con la misma semilla.
   - Avanza hasta que el episodio termina (`terminated`) o se trunca
     (`truncated`), acumulando la recompensa y contando pasos.
   - Registra valores `NaN`/`Inf` en las observaciones y guarda la primera
     observación de cada episodio para estimar el rango inicial.
   - Considera **caída** un episodio que termina (`terminated`) con una
     recompensa del paso `<= -100.0`.
3. Agrega las métricas (media, desviación, mínimo, máximo) y devuelve un
   diccionario.
4. Al ejecutarse como programa principal, imprime el resultado y lo persiste en
   `docs/M1_auditoria_raw.json` (UTF-8, indentado).

## Espacio de observación (24 dimensiones)

Según la documentación oficial, el estado no contiene coordenadas absolutas;
describe el robot en su marco local. Composición:

| Parámetro / Métrica | Valor | Tipo / Rango | Significado en el control continuo |
| :--- | :--- | :--- | :--- |
| Ángulo y velocidad angular del casco | 2 dims | `±π` rad / `±5` | Orientación e inercia rotacional del torso. |
| Velocidad lineal | 2 dims | `±5` | Componentes horizontal (avance) y vertical del casco. |
| Ángulos y velocidades articulares | 8 dims | `±π` rad / `±5` | Cadera y rodilla de cada pierna (posición y velocidad angular). |
| Contacto con el suelo | 2 dims | `{0, 1}` | Indica si cada pie está apoyado. |
| Sensores LiDAR | 10 dims | Distancias de rango | 10 mediciones del terreno por delante del robot. |

> El JSON crudo solo almacena las **4 primeras** componentes de `low`/`high`
> como muestra; las cotas completas del `Box` provienen de la documentación
> oficial de Gymnasium.

## Espacio de acción

| Parámetro / Métrica | Valor | Tipo / Rango | Significado en el control continuo |
| :--- | :--- | :--- | :--- |
| Acción de control | 4 dims | Continuo en `[-1, 1]` | Par normalizado de cadera y rodilla para cada una de las dos piernas. |

El entorno escala cada acción a un par de torsión real y aplica un pequeño coste
de energía por el esfuerzo motor.

## Función de recompensa (documentación oficial)

- Recompensa por **avanzar hacia delante**, acumulando hasta **300+** puntos si
  se alcanza el extremo del terreno.
- Penalización de **-100** si el robot **cae**.
- **Coste** por aplicar par de torsión en los motores (consumo energético).
- La variante `hardcore=True` (terreno con obstáculos) **no** se usa en esta
  auditoría.

## Resultados de la auditoría

Fuente: `docs/M1_auditoria_raw.json` (100 episodios, semillas `1000..1099`,
política aleatoria).

| Parámetro / Métrica | Valor | Tipo / Rango | Significado en el control continuo |
| :--- | :--- | :--- | :--- |
| Episodios auditados | `100` | Entero | Tamaño de muestra para estimar el desempeño base. |
| Rango de semillas | `1000..1099` | Enteros | Cobertura reproducible del muestreo aleatorio. |
| Retorno medio | `-101.15` | `float` | Recompensa acumulada media con política aleatoria. |
| Desviación estándar del retorno | `12.95` | `float >= 0` | Dispersión del retorno entre episodios. |
| Retorno mínimo | `-126.74` | `float` | Peor episodio (caída con coste motor). |
| Retorno máximo | `-67.99` | `float` | Mejor episodio de la muestra. |
| Longitud media | `456.7` pasos | `float` (pasos) | Duración media antes de terminar o truncar. |
| Tasa de caídas | `75.0 %` | `%` en `[0, 100]` | Proporción de episodios terminados por caída (`<= -100`). |
| Valores `NaN`/`Inf` | `0` | Entero | Indicador de estabilidad numérica de las observaciones. |
| Rango obs. inicial (mín) | `-0.016` | `float` | Valor mínimo observado en el primer estado de los episodios. |
| Rango obs. inicial (máx) | `1.0` | `float` | Valor máximo observado en el primer estado de los episodios. |

### Lectura de los resultados

- El retorno medio es claramente **negativo** (`-101.15`): con acciones
  aleatorias el robot cae casi de inmediato, y el retorno queda dominado por la
  penalización de **-100** más el coste motor.
- La **tasa de caídas del 75 %** confirma que la política aleatoria no mantiene
  el equilibrio; el 25 % restante termina por otras causas (p. ej. truncamiento
  temporal sin la condición de caída evaluada).
- La **longitud media de 456.7 pasos**, muy por debajo del límite temporal del
  entorno, es consistente con episodios que terminan por caída.
- El rango de la observación inicial (`-0.016 .. 1.0`) es coherente con los
  límites del `Box` y **no se detectaron valores `NaN`/`Inf`**, lo que indica
  un entorno numéricamente estable.

## Reproducibilidad

```bash
python src/audit_env.py
```

El script escribe `docs/M1_auditoria_raw.json` de forma relativa al directorio
de trabajo, por lo que debe ejecutarse desde la raíz del proyecto. La regla de
semillas (`1000 + i`) fija el reinicio y el espacio de acciones de cada episodio,
garantizando resultados repetibles.

## Limitaciones y siguientes pasos

- Es una **línea base aleatoria**, no una medida de rendimiento de un agente
  entrenado.
- La detección de caída es una **heurística** (`terminated` y recompensa
  `<= -100`), no un evento explícito del entorno.
- Se recomienda ampliar el rango de semillas y comparar contra políticas
  entrenadas en módulos posteriores.

## Referencias

- Gymnasium — *Bipedal Walker*: <https://gymnasium.farama.org/environments/box2d/bipedal_walker/>
- Script auditado: `src/audit_env.py`
- Resultados crudos: `docs/M1_auditoria_raw.json`
