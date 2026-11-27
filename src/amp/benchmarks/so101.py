"""SO-101: "so101-basic", the SO-101 arm's tabletop tasks in MuJoCo (docs/so101/DESIGN.md).

Standard library only: the launcher imports this module, and MuJoCo lives in the simulator's own
Python, not the launcher's.
"""

from __future__ import annotations

from .base import Benchmark, CorpusError, Unit, UnknownCorpus

TASK_SET = "so101"
EMBODIMENT = "so101_mujoco"
CORPUS = "so101-basic"
CONTROL_DT = 0.05
EPISODES = 50
DEFAULT_EPISODES = 5
EPISODE_LENGTH_S = 120.0
# A guess at one episode's wall time (the agent's thinking dominates), for run-order planning.
EST_S = 600.0
LIFT_CUBE = "lift_cube"
LIFT_M = 0.05
# The cube must stay raised this long, without a break, to count: a knock or a throw does not.
LIFT_HOLD_S = 1.0
CUBE_IN_BOWL = "cube_in_bowl"
# The cube must rest in the bowl this long, gripper open and away, without a break.
BOWL_HOLD_S = 1.0
TASKS = {
    LIFT_CUBE: {
        "name": LIFT_CUBE,
        # Not "5 cm above the table": the robot server strips "<number> above the table" from what
        # the agent reads (robot_server/table_redact.py), which would hide the height asked for.
        "instruction": "Pick up the red cube, raise it by at least 5 cm and hold it there for at "
                       "least one second.",
        "attributes": [TASK_SET],
        "episode_length_s": EPISODE_LENGTH_S,
    },
    CUBE_IN_BOWL: {
        "name": CUBE_IN_BOWL,
        # No "table" in it, so the robot server's redaction (table_redact.py) leaves it as written.
        "instruction": "Pick up the red cube and put it in the blue bowl. Then open the gripper "
                       "and move it away from the bowl. The cube must stay in the bowl for at "
                       "least one second.",
        "attributes": [TASK_SET],
        "episode_length_s": EPISODE_LENGTH_S,
    },
}
SUCCESS = {
    LIFT_CUBE: f"cube at least {LIFT_M} m above its start for {LIFT_HOLD_S} s",
    CUBE_IN_BOWL: f"cube resting in the bowl, gripper open and clear, for {BOWL_HOLD_S} s",
}

BENCHMARK = Benchmark(name="so101", task_sets=(TASK_SET,), default_corpus=CORPUS,
                      embodiments={TASK_SET: EMBODIMENT})


def known_corpora() -> list[str]:
    return [CORPUS]


def corpus_names() -> list[str]:
    return [CORPUS]


def _check(name: str) -> None:
    if name != CORPUS:
        raise UnknownCorpus(name, known_corpora())


def catalog_tasks() -> list[dict]:
    """Every task, as the backend declares it at /sim/catalog."""
    return [dict(t) for t in TASKS.values()]


def task_set_of(name: str) -> str:
    return TASK_SET


def corpus_tasks(name: str) -> list[str]:
    _check(name)
    return list(TASKS)


def _select(name: str, tasks: tuple[str, ...] | None) -> list[str]:
    _check(name)
    if tasks is None:
        return list(TASKS)
    if not tasks:
        raise CorpusError("tasks, when given, must name at least one task")
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown:
        raise CorpusError(f"tasks not in {name}: {unknown}")
    return [t for t in TASKS if t in set(tasks)]


def _episodes(episodes: int | None) -> int:
    n = DEFAULT_EPISODES if episodes is None else int(episodes)
    if not 1 <= n <= EPISODES:
        raise CorpusError(f"episodes must be 1-{EPISODES}, got {n}")
    return n


def expand(name: str, episodes: int | None = None,
           tasks: tuple[str, ...] | None = None) -> list[Unit]:
    """The corpus's units: the first `episodes` seeded episodes of each task."""
    n = _episodes(episodes)
    return [Unit(t, k, TASK_SET, EST_S) for t in _select(name, tasks) for k in range(n)]


def corpus_meta(name: str, episodes: int | None = None,
                tasks: tuple[str, ...] | None = None) -> dict:
    """What a run of the corpus depends on."""
    listed, n = _select(name, tasks), _episodes(episodes)
    return {"name": name, "task_set": TASK_SET, "tasks": len(listed), "episodes_per_task": n,
            "all_tasks": len(listed) == len(TASKS), "units": len(listed) * n,
            "embodiment": EMBODIMENT, "control_dt": CONTROL_DT,
            "episode_length_s": EPISODE_LENGTH_S, "simulator": "MuJoCo",
            "success": "; ".join(SUCCESS[t] for t in listed)}
