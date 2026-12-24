"""Проверки метрики усилий приводов EVA (без изменения PPO reward)."""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from sim.env import EvaBodyEnv, JOINT_NAMES  # noqa: E402


def test_effort_shape_and_groups():
    env = EvaBodyEnv()
    env.reset(stand=True)
    stats = env.actuator_effort()

    assert len(env._act) == 65
    assert set(stats["groups"]) == {"legs", "torso", "arms"}
    assert sum(len(v) for v in env._actuator_groups.values()) == 65
    assert all(len(v) > 0 for v in env._actuator_groups.values())
    assert np.isfinite([stats["mean_abs"], stats["rms"], stats["peak"]]).all()
    assert 0.0 <= stats["mean_abs"] <= stats["rms"] <= 1.0
    assert 0.0 <= stats["peak"] <= 1.0
    for group in stats["groups"].values():
        assert 0.0 <= group["mean_abs"] <= group["rms"] <= 1.0
        assert 0.0 <= group["peak"] <= 1.0


def test_effort_detects_arm_load_without_changing_observation_contract():
    env = EvaBodyEnv()
    env.reset(stand=True)
    baseline = env.actuator_effort()

    targets = np.zeros(len(JOINT_NAMES))
    targets[JOINT_NAMES.index("shoulder_flex_r")] = 1.0
    env.set_targets(targets)
    mujoco.mj_forward(env.model, env.data)
    loaded = env.actuator_effort()

    assert loaded["groups"]["arms"]["rms"] > baseline["groups"]["arms"]["rms"]
    assert loaded["groups"]["arms"]["peak"] > 0.0
    assert loaded["groups"]["legs"]["rms"] == baseline["groups"]["legs"]["rms"]
    assert env.observation().shape == (182,)


def test_effort_is_read_only():
    env = EvaBodyEnv()
    env.reset(stand=True)
    before_qpos = env.data.qpos.copy()
    before_qvel = env.data.qvel.copy()
    env.actuator_effort()
    assert np.array_equal(before_qpos, env.data.qpos)
    assert np.array_equal(before_qvel, env.data.qvel)


if __name__ == "__main__":
    for test in (test_effort_shape_and_groups,
                 test_effort_detects_arm_load_without_changing_observation_contract,
                 test_effort_is_read_only):
        test()
        print(f"[OK] {test.__name__}")
    print("ИТОГ: 3/3")
