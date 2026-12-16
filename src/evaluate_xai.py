"""Evaluación final en Test (seeds 1000..1049), Análisis de Fallos y XAI (Módulo 3)."""

import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.baseline import politica_heuristica


def crear_env_eval(seed: int, vec_norm_path: Path | None = None, render_mode: str | None = None):
    def _init():
        env = gym.make("BipedalWalker-v3", render_mode=render_mode)
        env.reset(seed=seed)
        return env

    venv = DummyVecEnv([_init])
    if vec_norm_path and vec_norm_path.exists():
        venv = VecNormalize.load(str(vec_norm_path), venv)
        venv.training = False
        venv.norm_reward = False
    return venv


def evaluar_modelo_test(nombre: str, modelo=None, vec_norm_path: Path | None = None,
                        tipo_baseline: str | None = None, n_episodios: int = 50, seed_base: int = 1000):
    retornos, longitudes, caidas = [], [], 0
    episodios_detalle = []

    for i in range(n_episodios):
        seed = seed_base + i
        venv = crear_env_eval(seed, vec_norm_path=vec_norm_path)
        obs = venv.reset()
        done = False
        retorno_ep = 0.0
        pasos = 0
        traza_obs, traza_act, traza_rew = [], [], []

        while not done:
            # Guardamos observación cruda (sin normalizar) para interpretación física
            obs_raw = venv.get_original_obs()[0] if isinstance(venv, VecNormalize) else obs[0]
            traza_obs.append(obs_raw.copy())

            if modelo is not None:
                accion, _ = modelo.predict(obs, deterministic=True)
            elif tipo_baseline == "aleatoria":
                venv.action_space.seed(seed + pasos)
                accion = np.array([venv.action_space.sample()])
            elif tipo_baseline == "heuristica":
                accion = np.array([politica_heuristica(pasos)])
            else:
                raise ValueError("Debe especificarse modelo o tipo_baseline")

            traza_act.append(accion[0].copy())
            obs, rew, dones, _infos = venv.step(accion)
            r_raw = float(venv.get_original_reward()[0]) if isinstance(venv, VecNormalize) else float(rew[0])
            traza_rew.append(r_raw)
            retorno_ep += r_raw
            pasos += 1
            done = bool(dones[0])

            if done and r_raw <= -50.0:
                caidas += 1

        venv.close()
        retornos.append(retorno_ep)
        longitudes.append(pasos)
        episodios_detalle.append({
            "seed": seed,
            "retorno": round(retorno_ep, 2),
            "pasos": pasos,
            "cayo": bool(traza_rew[-1] <= -50.0),
            "obs": np.array(traza_obs),
            "act": np.array(traza_act),
            "rew": np.array(traza_rew),
        })

    resumen = {
        "modelo": nombre,
        "n_episodios_test": n_episodios,
        "semillas": f"{seed_base}..{seed_base + n_episodios - 1}",
        "retorno_medio": round(float(np.mean(retornos)), 2),
        "retorno_std": round(float(np.std(retornos)), 2),
        "retorno_min": round(float(np.min(retornos)), 2),
        "retorno_max": round(float(np.max(retornos)), 2),
        "supervivencia_pct": round(100.0 * (1.0 - caidas / n_episodios), 1),
        "longitud_media": round(float(np.mean(longitudes)), 1),
    }
    return resumen, episodios_detalle


def grabar_gif_episodio(seed: int, modelo, vec_norm_path: Path, ruta_salida: Path):
    venv = crear_env_eval(seed, vec_norm_path=vec_norm_path, render_mode="rgb_array")
    obs = venv.reset()
    frames = []
    done = False
    pasos = 0
    while not done and pasos < 1600:
        if pasos % 3 == 0:  # 1 de cada 3 frames para GIF ligero y fluido
            frame = venv.envs[0].render()
            frames.append(frame)
        accion, _ = modelo.predict(obs, deterministic=True)
        obs, _, dones, _ = venv.step(accion)
        done = bool(dones[0])
        pasos += 1
    venv.close()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(ruta_salida, frames, fps=20)


def xai_perturbacion_sensores(modelo, vec_norm_path: Path, n_episodios: int = 15, seed_base: int = 1000):
    """Mide la caída de retorno al inyectar ruido gaussiano (sigma=0.5) en cada grupo de sensores."""
    grupos = {
        "Sin ruido (Base)": [],
        "Torso (ángulo/vel angular)": [0, 1],
        "Velocidad lineal (vx, vy)": [2, 3],
        "Articulaciones (caderas/rodillas)": list(range(4, 12)),
        "Contactos pies con suelo": [8, 13],
        "Sensores LiDAR terreno (10 haz)": list(range(14, 24)),
    }
    resultados = {}
    rng = np.random.default_rng(42)

    for nombre_grupo, indices in grupos.items():
        retornos = []
        for i in range(n_episodios):
            venv = crear_env_eval(seed_base + i, vec_norm_path=vec_norm_path)
            obs = venv.reset()
            done = False
            ret_ep = 0.0
            while not done:
                obs_pert = obs.copy()
                if indices:
                    obs_pert[0, indices] += rng.normal(0.0, 0.5, size=len(indices))
                accion, _ = modelo.predict(obs_pert, deterministic=True)
                obs, _rew, dones, _ = venv.step(accion)
                r_raw = float(venv.get_original_reward()[0])
                ret_ep += r_raw
                done = bool(dones[0])
            venv.close()
            retornos.append(ret_ep)
        resultados[nombre_grupo] = round(float(np.mean(retornos)), 2)

    return resultados


if __name__ == "__main__":
    # Seleccionar el mejor run de PPO (ppo_seed123) y SAC (sac_seed42)
    ppo_dir = Path("artifacts/ppo_seed123")
    sac_dir = Path("artifacts/sac_seed42")

    ppo_model = PPO.load(ppo_dir / "best_model.zip", device="cpu")
    sac_model = SAC.load(sac_dir / "best_model.zip", device="cpu")

    res_rand, _ = evaluar_modelo_test("Baseline Aleatoria", tipo_baseline="aleatoria")
    res_heur, _ = evaluar_modelo_test("Baseline Heurística", tipo_baseline="heuristica")
    res_sac, _ = evaluar_modelo_test("SAC (seed 42)", modelo=sac_model, vec_norm_path=sac_dir / "vec_normalize.pkl")
    res_ppo, detalles_ppo = evaluar_modelo_test("PPO Best (seed 123)", modelo=ppo_model, vec_norm_path=ppo_dir / "vec_normalize.pkl")

    tabla_test = [res_rand, res_heur, res_sac, res_ppo]
    print("=== RESULTADOS EN TEST INTOCABLE (SEEDS 1000..1049) ===")
    for r in tabla_test:
        print(r)

    # Seleccionar 3 fallos reales de PPO (los 3 peores retornos en test)
    detalles_ordenados = sorted(detalles_ppo, key=lambda d: d["retorno"])
    tres_fallos = detalles_ordenados[:3]
    fallos_resumen = []

    for idx, f in enumerate(tres_fallos, 1):
        gif_path = Path(f"artifacts/fallos/fallo_{idx}_seed{f['seed']}.gif")
        grabar_gif_episodio(f["seed"], ppo_model, ppo_dir / "vec_normalize.pkl", gif_path)
        obs_final = f["obs"][-1]
        fallos_resumen.append({
            "fallo_num": idx,
            "seed": f["seed"],
            "retorno": f["retorno"],
            "pasos_hasta_fallo": f["pasos"],
            "cayo": f["cayo"],
            "hull_angle_final_rad": round(float(obs_final[0]), 3),
            "vel_x_final": round(float(obs_final[2]), 3),
            "lidar_frontal_min": round(float(np.min(obs_final[14:24])), 3),
            "gif": str(gif_path),
        })

    # Segunda técnica XAI: Perturbación de sensores
    xai_sensores = xai_perturbacion_sensores(ppo_model, ppo_dir / "vec_normalize.pkl")
    print("\n=== XAI: SENSIBILIDAD POR PERTURBACIÓN DE SENSORES ===")
    print(json.dumps(xai_sensores, indent=2, ensure_ascii=False))

    # Guardar artefactos JSON
    salida_json = {
        "evaluacion_test": tabla_test,
        "tres_fallos_reales": fallos_resumen,
        "xai_perturbacion_sensores": xai_sensores,
    }
    Path("artifacts/M3_evaluacion_test.json").write_text(
        json.dumps(salida_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generar figura XAI (Trazas del peor fallo vs episodio exitoso + Importancia de sensores)
    mejor_ep = detalles_ordenados[-1]
    peor_ep = tres_fallos[0]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Módulo 3: Interpretabilidad (XAI), Trazas de Política y Análisis de Fallos", fontsize=13, fontweight="bold")

    # 1. Trazas de ángulo del torso (hull angle) en fallo vs éxito
    axes[0, 0].plot(peor_ep["obs"][:, 0], label=f"Fallo #1 (seed {peor_ep['seed']}, R={peor_ep['retorno']})", color="#d9534f")
    axes[0, 0].plot(mejor_ep["obs"][:len(peor_ep["obs"]) + 100, 0], label=f"Éxito (seed {mejor_ep['seed']}, R={mejor_ep['retorno']})", color="#2ca02c", alpha=0.8)
    axes[0, 0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[0, 0].set_title("Traza XAI 1: Inclinación del Torso (Hull Angle)")
    axes[0, 0].set_xlabel("Paso de tiempo")
    axes[0, 0].set_ylabel("Ángulo (rad)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    # 2. Trazas de par motor aplicado en cadera 1 vs rodilla 1 durante el fallo
    axes[0, 1].plot(peor_ep["act"][:, 0], label="Par Cadera 1 (hip_1)", color="#1f77b4")
    axes[0, 1].plot(peor_ep["act"][:, 1], label="Par Rodilla 1 (knee_1)", color="#ff7f0e")
    axes[0, 1].set_title(f"Traza XAI 2: Saturación de Motores en Fallo #1 (seed {peor_ep['seed']})")
    axes[0, 1].set_xlabel("Paso de tiempo")
    axes[0, 1].set_ylabel("Torque normalizado [-1, 1]")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    # 3. Velocidad horizontal (vel_x) comparada
    axes[1, 0].plot(peor_ep["obs"][:, 2], label="Vel X en Fallo #1", color="#d9534f")
    axes[1, 0].plot(mejor_ep["obs"][:len(peor_ep["obs"]) + 100, 2], label="Vel X en Éxito", color="#2ca02c", alpha=0.8)
    axes[1, 0].set_title("Traza XAI 3: Velocidad Horizontal de Avance")
    axes[1, 0].set_xlabel("Paso de tiempo")
    axes[1, 0].set_ylabel("Velocidad X")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    # 4. Importancia por perturbación de sensores
    nombres_g = list(xai_sensores.keys())
    valores_g = list(xai_sensores.values())
    colores_b = ["#2ca02c" if i == 0 else "#d9534f" if v < 150 else "#f0ad4e" for i, v in enumerate(valores_g)]
    axes[1, 1].barh(nombres_g[::-1], valores_g[::-1], color=colores_b[::-1])
    axes[1, 1].set_title("XAI Perturbación: Retorno al Inyectar Ruido por Sensor")
    axes[1, 1].set_xlabel("Retorno medio (15 episodios)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("docs/M3_trazas_y_fallos.png", dpi=150)
    print("\nGráfica XAI guardada en docs/M3_trazas_y_fallos.png y GIFs en artifacts/fallos/")
