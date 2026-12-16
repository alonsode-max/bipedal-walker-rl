from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.wrappers import ClipAction
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def recolectar_datos_crudos(n_pasos: int = 2000, seed: int = 42):
    env = gym.make("BipedalWalker-v3")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    obs_list, rew_list = [], []

    for _ in range(n_pasos):
        accion = env.action_space.sample()
        obs, rew, terminated, truncated, _ = env.step(accion)
        obs_list.append(obs)
        rew_list.append(rew)
        if terminated or truncated:
            obs, _ = env.reset()

    env.close()
    return np.array(obs_list), np.array(rew_list)


def recolectar_datos_preprocesados(n_pasos: int = 2000, seed: int = 42):
    def make_env():
        e = gym.make("BipedalWalker-v3")
        e = ClipAction(e)
        return e

    vec_env = DummyVecEnv([make_env])
    vec_env.seed(seed)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)

    obs = vec_env.reset()
    obs_list, rew_list = [], []

    for _ in range(n_pasos):
        accion = np.array([vec_env.action_space.sample()])
        obs, rew, _dones, _ = vec_env.step(accion)
        obs_list.append(obs[0])
        rew_list.append(rew[0])

    vec_env.close()
    return np.array(obs_list), np.array(rew_list)


if __name__ == "__main__":
    obs_raw, rew_raw = recolectar_datos_crudos()
    obs_prep, rew_prep = recolectar_datos_preprocesados()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Módulo 1: Impacto del Preprocesado (Antes vs. Después)", fontsize=14, fontweight="bold")

    # Sensores seleccionados: 0 (hull angle), 2 (vel x), 8 (hip 1), 14 (lidar 0)
    sensores = [0, 2, 8, 14]
    nombres = ["Hull Angle", "Vel X", "Hip 1 Angle", "LiDAR 0"]

    axes[0, 0].boxplot([obs_raw[:, s] for s in sensores], tick_labels=nombres)
    axes[0, 0].set_title("Observaciones CRUDAS (escalas heterogéneas)")
    axes[0, 0].set_ylabel("Valor original")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].boxplot([obs_prep[:, s] for s in sensores], tick_labels=nombres)
    axes[0, 1].set_title("Observaciones NORMALIZADAS (VecNormalize)")
    axes[0, 1].set_ylabel("Valor estandarizado (z-score)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].hist(rew_raw, bins=40, color="#d9534f", alpha=0.85)
    axes[1, 0].set_title(f"Recompensas CRUDAS (min={rew_raw.min():.1f}, max={rew_raw.max():.2f})")
    axes[1, 0].set_xlabel("Recompensa por paso")
    axes[1, 0].set_ylabel("Frecuencia")
    axes[1, 0].set_yscale("log")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].hist(rew_prep, bins=40, color="#5cb85c", alpha=0.85)
    axes[1, 1].set_title(f"Recompensas NORMALIZADAS (min={rew_prep.min():.2f}, max={rew_prep.max():.2f})")
    axes[1, 1].set_xlabel("Recompensa escalada")
    axes[1, 1].set_ylabel("Frecuencia")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    Path("docs").mkdir(exist_ok=True)
    salida = Path("docs/M1_preprocesado.png")
    plt.savefig(salida, dpi=150)
    print(f"Gráfica generada correctamente en: {salida}")
    print(f"Obs crudas std media: {obs_raw.std(axis=0).mean():.3f} -> Obs norm std media: {obs_prep.std(axis=0).mean():.3f}")
    print(f"Rew cruda min/max: [{rew_raw.min():.2f}, {rew_raw.max():.2f}] -> Rew norm min/max: [{rew_prep.min():.2f}, {rew_prep.max():.2f}]")
