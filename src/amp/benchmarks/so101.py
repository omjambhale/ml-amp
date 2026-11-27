"""SO-101: "so101-basic", the SO-101 arm's tabletop tasks in MuJoCo (docs/so101.md), and
"so101-isaac", the SO-101 in RoboLab's BananaInBowl on Isaac Sim (docs/so101.md, section 6).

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

# The SO-101 in RoboLab's BananaInBowl scene on Isaac Sim (amp.robots.so101.isaac). One fixed
# layout, RoboLab's own success check (object_in_container: inside, touching the bowl, gripper off).
ISAAC_TASK_SET = "so101_isaac"
ISAAC_EMBODIMENT = "so101_isaac"
ISAAC_CORPUS = "so101-isaac"
ISAAC_EPISODES = 1
BANANA_IN_BOWL = "banana_in_bowl"
ISAAC_TASKS = {
    BANANA_IN_BOWL: {
        "name": BANANA_IN_BOWL,
        "instruction": "Pick up the banana and place it in the bowl",   # RoboLab's own text
        "attributes": [ISAAC_TASK_SET],
        "episode_length_s": EPISODE_LENGTH_S,
    },
}
ISAAC_SUCCESS = {BANANA_IN_BOWL: "RoboLab's object_in_container: the banana in the bowl, touching "
                                 "it, the gripper off it"}
# Kit starts in about a minute here, its first start on a machine compiles shaders for longer.
LOAD_TIMEOUT_S = {ISAAC_TASK_SET: 900.0}

# corpus -> (task set, tasks, success, episodes available, default episodes, embodiment, simulator)
_CORPORA = {
    CORPUS: (TASK_SET, TASKS, SUCCESS, EPISODES, DEFAULT_EPISODES, EMBODIMENT, "MuJoCo"),
    ISAAC_CORPUS: (ISAAC_TASK_SET, ISAAC_TASKS, ISAAC_SUCCESS, ISAAC_EPISODES, ISAAC_EPISODES,
                   ISAAC_EMBODIMENT, "Isaac Sim (RoboLab)"),
}

BENCHMARK = Benchmark(name="so101", task_sets=(TASK_SET, ISAAC_TASK_SET), default_corpus=CORPUS,
                      embodiments={TASK_SET: EMBODIMENT, ISAAC_TASK_SET: ISAAC_EMBODIMENT})


def known_corpora() -> list[str]:
    return list(_CORPORA)


def corpus_names() -> list[str]:
    return list(_CORPORA)


def _check(name: str) -> None:
    if name not in _CORPORA:
        raise UnknownCorpus(name, known_corpora())


def catalog_tasks(name: str = CORPUS) -> list[dict]:
    """Every task of a corpus, as the backend declares it at /sim/catalog."""
    _check(name)
    return [dict(t) for t in _CORPORA[name][1].values()]


def task_set_of(name: str) -> str:
    """The task set of a task (by task name)."""
    return ISAAC_TASK_SET if name in ISAAC_TASKS else TASK_SET


def corpus_tasks(name: str) -> list[str]:
    _check(name)
    return list(_CORPORA[name][1])


def _select(name: str, tasks: tuple[str, ...] | None) -> list[str]:
    _check(name)
    known = _CORPORA[name][1]
    if tasks is None:
        return list(known)
    if not tasks:
        raise CorpusError("tasks, when given, must name at least one task")
    unknown = sorted(set(tasks) - set(known))
    if unknown:
        raise CorpusError(f"tasks not in {name}: {unknown}")
    return [t for t in known if t in set(tasks)]


def _episodes(episodes: int | None, name: str = CORPUS) -> int:
    top, default = _CORPORA[name][3], _CORPORA[name][4]
    n = default if episodes is None else int(episodes)
    if not 1 <= n <= top:
        raise CorpusError(f"episodes must be 1-{top}, got {n}")
    return n


def expand(name: str, episodes: int | None = None,
           tasks: tuple[str, ...] | None = None) -> list[Unit]:
    """The corpus's units: the first `episodes` seeded episodes of each task."""
    listed = _select(name, tasks)
    n = _episodes(episodes, name)
    return [Unit(t, k, _CORPORA[name][0], EST_S) for t in listed for k in range(n)]


def corpus_meta(name: str, episodes: int | None = None,
                tasks: tuple[str, ...] | None = None) -> dict:
    """What a run of the corpus depends on."""
    listed = _select(name, tasks)
    n = _episodes(episodes, name)
    task_set, known, success, _, _, embodiment, simulator = _CORPORA[name]
    return {"name": name, "task_set": task_set, "tasks": len(listed), "episodes_per_task": n,
            "all_tasks": len(listed) == len(known), "units": len(listed) * n,
            "embodiment": embodiment, "control_dt": CONTROL_DT,
            "episode_length_s": EPISODE_LENGTH_S, "simulator": simulator,
            "success": "; ".join(success[t] for t in listed)}
