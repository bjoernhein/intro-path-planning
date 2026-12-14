# coding: utf-8

"""
Benchmarks with a planar manipulator for the project assignments of the course "Innovative Konzepte zur
Programmierung von Industrierobotern". See IP-X-2-Project-Benchmarks.ipynb.

Every benchmark exists for 2, 4 and 6 degrees of freedom. The base of the robot is in the origin, its total
length is always 3.0 (see planarRobot), so the scene in the work space is the same for every number of joints
and the results can be compared. The limits of all joints are [-pi, pi], the joints do not wrap around.

    Kin pillar       a pillar on each side of the base: a stretched arm cannot pass, the robot has to fold
    Kin window       the arm has to be threaded through a window in a wall close to the base
    Kin slot         the end of the arm has to reach into a slot between two bars
    Kin clutter      many small obstacles inside the reach of the robot (the same seed gives the same scene)
    Kin stations     few obstacles, a start and four goal configurations (goalList, for roundtrips)
    Kin tunnel       the robot has to fold inside a tunnel, few free configurations (4 and 6 joints only)
    Kin separated    not solvable: the first link cannot pass two obstacles close to the base

Usage:

    from IPProjectBenchmarksKin import kinBenchmarks, kinWindow
    benchmarks = kinBenchmarks(4)            # all benchmarks for 4 degrees of freedom
    hard = kinWindow(6, window=0.5)

    python IPProjectBenchmarksKin.py overview.png      # draws all benchmarks into one figure

Additionally shelf() returns the scene for placing objects into a shelf (goals given in the work space, robot
not included).
"""

import math
import random

from shapely.geometry import Point, box

from IPBenchmark import Benchmark
from IPEnvironmentKin import KinChainCollisionChecker
from IPPlanarManipulator import PlanarRobot

REACH = 3.0
DOFS = (2, 4, 6)


def planarRobot(dof, reach=REACH):
    """Planar robot with dof joints, all links have the same length, the total length is reach."""
    robot = PlanarRobot(n_joints=dof)
    for joint in robot.joints:
        joint.a = reach / dof
    return robot


def jointLimits(dof):
    return [[-math.pi, math.pi] for _ in range(dof)]


def _benchmark(name, dof, scene, startList, goalList, description, level):
    checker = KinChainCollisionChecker(planarRobot(dof), scene, limits=jointLimits(dof), fk_resolution=0.05)
    return Benchmark(f"{name} ({dof} DoF)", checker, startList, goalList, description, level)


def _stretched(dof, angle):
    """Stretched arm pointing in the direction angle [rad]."""
    return [angle] + [0.0] * (dof - 1)


# Start and goal configurations, which cannot be given by a simple rule. They were found by sampling: the end of
# the arm is in the wanted region, the configuration has a large distance to the obstacles.
_configurations = {('tunnel', 4): [0.471, -1.588, 1.276, 2.569],
 ('tunnel', 6): [0.289, -0.167, -1.15, 1.689, 2.263, 2.44],
 ('window', 2): [-0.181, 0.866],
 ('slot', 2): [1.516, -1.515],
 ('clutter_start', 2): [-2.523, -2.0],
 ('clutter_goal', 2): [-1.205, 1.267],
 ('stations_start', 2): [-0.473, -1.652],
 ('stations_goals', 2): [[1.018, -0.675], [-2.718, -1.721], [-1.997, -1.715], [-0.229, -0.488]],
 ('window', 4): [-0.552, 0.925, -0.159, 0.611],
 ('slot', 4): [0.037, 1.413, 0.077, -1.552],
 ('clutter_start', 4): [-1.824, -1.654, -1.24, 1.078],
 ('clutter_goal', 4): [-1.82, 1.333, -0.396, 1.559],
 ('stations_start', 4): [0.104, -1.422, -0.62, 0.145],
 ('stations_goals', 4): [[0.747, 0.567, -0.411, -1.088],
                         [2.428, 0.116, 0.759, -1.311],
                         [-1.782, -0.679, -1.101, -0.246],
                         [0.858, -1.935, 0.102, 0.199]],
 ('window', 6): [-0.976, 1.15, 0.229, -0.2, -0.129, 1.401],
 ('slot', 6): [2.247, -1.18, -0.221, -0.277, -0.456, -0.126],
 ('clutter_start', 6): [-2.002, -0.452, -0.698, -1.413, 0.3, -0.156],
 ('clutter_goal', 6): [-2.201, 0.786, 1.322, -0.354, -0.011, -0.889],
 ('stations_start', 6): [0.35, -1.35, -0.883, 0.818, -0.674, -0.827],
 ('stations_goals', 6): [[0.88, -0.374, 1.247, -0.361, -1.07, -0.491],
                         [1.583, -0.287, 0.588, 0.798, 0.655, -0.029],
                         [-1.121, -1.192, -0.368, -0.183, -1.25, 0.687],
                         [0.725, -1.022, -0.632, -0.724, 1.306, 0.562]]}


def kinPillar(dof, radius=0.4):
    """A pillar on the x-axis on each side of the base. The stretched arm has to get from one side of the
    pillar to the other one."""
    scene = {"pillar_right": Point(2.0, 0.0).buffer(radius), "pillar_left": Point(-2.0, 0.0).buffer(radius)}
    description = ("Start and goal are stretched arms on both sides of a pillar. The direct connection collides, "
                   "the robot has to fold to pass the pillar.")
    return _benchmark("Kin pillar", dof, scene, [_stretched(dof, math.radians(50))],
                      [_stretched(dof, math.radians(-50))], description, 1)


def kinWindow(dof, window=0.7, thickness=0.2):
    """A wall at x = 1.7 with a window around the x-axis. Start: the arm is on the left side of the wall.
    Goal: the arm is threaded through the window, its end is behind the wall."""
    x, w = 1.7, window / 2
    scene = {"wall_lower": box(x, -3.3, x + thickness, -w), "wall_upper": box(x, w, x + thickness, 3.3)}
    description = (f"The arm has to be threaded through a window ({window:.2f} wide) in a wall. The free "
                   "configurations behind the wall are connected to the rest only by a narrow passage.")
    return _benchmark("Kin window", dof, scene, [_stretched(dof, math.radians(150))],
                      [_configurations[("window", dof)]], description, 3)


def kinSlot(dof, slot=0.5, thickness=0.15):
    """Two horizontal bars above the base, the slot between them is open to the left. Goal: the end of the arm is
    inside the slot."""
    y, s = 1.5, slot / 2
    x0, x1 = 1.15, 2.15
    scene = {"bar_lower": box(x0, y - s - thickness, x1, y - s), "bar_upper": box(x0, y + s, x1, y + s + thickness),
             "back": box(x1, y - s - thickness, x1 + thickness, y + s + thickness)}
    description = (f"The end of the arm has to reach into a slot ({slot:.2f} wide). The last links have to be "
                   "aligned with the slot before they enter it.")
    return _benchmark("Kin slot", dof, scene, [_stretched(dof, math.radians(-150))],
                      [_configurations[("slot", dof)]], description, 3)


def _clutterScene(number, seed, radius):
    generator = random.Random(seed)
    scene = {}
    while len(scene) < number:
        r, phi = generator.uniform(0.9, REACH), generator.uniform(-math.pi, math.pi)
        obstacle = Point(r * math.cos(phi), r * math.sin(phi)).buffer(generator.uniform(*radius))
        if all(obstacle.distance(other) > 0.45 for other in scene.values()):
            scene[f"disc{len(scene)}"] = obstacle
    return scene


def kinClutter(dof, number=8, seed=5):
    """Small discs of random position and size inside the reach of the robot. The same seed gives the same
    scene."""
    scene = _clutterScene(number, seed, (0.12, 0.25))
    description = (f"{number} small obstacles inside the reach of the robot (seed {seed}): many ways around the "
                   "obstacles, most straight connections in the joint space collide.")
    return _benchmark("Kin clutter", dof, scene, [_configurations[("clutter_start", dof)]],
                      [_configurations[("clutter_goal", dof)]], description, 2)


def kinStations(dof):
    """Few obstacles, a start and four goal configurations. goalList holds all goals: a roundtrip has to visit
    every one of them."""
    scene = _clutterScene(4, 11, (0.2, 0.3))
    description = ("A start and four goal configurations between a few obstacles, for roundtrips. Goals with a "
                   "small distance in the joint space are not necessarily connected by a short path.")
    return _benchmark("Kin stations", dof, scene, [_configurations[("stations_start", dof)]],
                      _configurations[("stations_goals", dof)], description, 2)


def kinSeparated(dof):
    """Not solvable: two small obstacles close to the base, the first link collides at +90 and at -90 degrees.
    The first joint cannot get from 0 to 170 degrees."""
    scene = {"stop_upper": Point(0.0, 0.3).buffer(0.08), "stop_lower": Point(0.0, -0.3).buffer(0.08)}
    description = ("Not solvable: the first link cannot pass the two obstacles close to the base. A planner "
                   "has to stop and report the failure, it cannot prove that there is no path.")
    return _benchmark("Kin separated (unsolvable)", dof, scene, [_stretched(dof, 0.0)],
                      [_stretched(dof, math.radians(170))], description, 4)


def kinTunnel(dof, width=1.0):
    """The robot is inside a tunnel along the x-axis. Start: stretched arm. Goal: the arm is folded, its end is
    close to the base. Only for 4 and more joints: with 2 joints the arm cannot fold inside the tunnel."""
    if dof < 4:
        raise ValueError("kinTunnel needs at least 4 joints")
    w = width / 2
    scene = {"wall_upper": box(-3.3, w, 3.3, w + 0.2), "wall_lower": box(-3.3, -w - 0.2, 3.3, -w)}
    description = (f"The robot has to fold inside a tunnel ({width:.2f} wide). Only a small part of the "
                   "configurations is free, uniform sampling rejects most samples.")
    return _benchmark("Kin tunnel", dof, scene, [_stretched(dof, 0.0)], [_configurations[("tunnel", dof)]],
                      description, 3)


def kinBenchmarks(dof):
    """All benchmarks for the given number of joints (the tunnel only for 4 and more joints)."""
    benchmarks = [kinPillar(dof), kinWindow(dof), kinSlot(dof), kinClutter(dof), kinStations(dof)]
    return benchmarks + ([kinTunnel(dof)] if dof >= 4 else []) + [kinSeparated(dof)]


def shelf():
    """Scene for placing objects into a shelf. The goals are given in the work space, not as configurations.
    The robot is not included: its base is meant to be in the origin, a total length of about 4.0 is sufficient
    to reach all compartments and all objects.

    Returns a dict:
        "scene":        obstacles in the work space (shelf and table)
        "objects":      name -> geometry of the object at its start position on the table
        "compartments": name -> free area inside the compartment
        "assignment":   name of the object -> name of the compartment
    The compartments are open to the left (towards the robot). The object "tall" only fits into the
    compartment "top", the object "wide" fits into "middle" only with little space left.
    """
    t = 0.1                                   # thickness of the boards
    x0, x1 = 2.2, 3.4                         # front and back of the shelf
    levels = [-0.4, 0.4, 0.95, 1.95]          # upper side of the boards
    scene = {"table": box(-3.2, -1.3, -1.6, -1.1), "shelf_back": box(x1, levels[0] - t, x1 + t, levels[-1])}
    for i, y in enumerate(levels):
        scene[f"shelf_board{i}"] = box(x0, y - t, x1, y)
    names = ["bottom", "middle", "top"]
    compartments = {name: box(x0, levels[i], x1, levels[i + 1] - t) for i, name in enumerate(names)}
    table = -1.1
    objects = {
        "small": box(-2.9, table, -2.6, table + 0.3),
        "wide": box(-2.4, table, -1.8, table + 0.4),
        "tall": box(-3.15, table, -2.95, table + 0.8),
    }
    return {"scene": scene, "objects": objects, "compartments": compartments,
            "assignment": {"small": "bottom", "wide": "middle", "tall": "top"}}


def drawBenchmark(benchmark, ax):
    """Obstacles in the work space, the robot in its start (green) and goal (red) configurations."""
    from IPEnvironmentKin import planarRobotVisualize

    checker = benchmark.collisionChecker
    checker.drawObstacles(ax, inWorkspace=True)
    for configurations, color in ((benchmark.goalList, "tab:red"), (benchmark.startList, "tab:green")):
        for q in configurations:
            checker.kin_chain.move(q)
            planarRobotVisualize(checker.kin_chain, ax, color=color, linewidth=2.0)
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.4, 3.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(benchmark.name, fontsize=11)


def drawOverview(fileName=None):
    """All benchmarks (one row for every number of joints) and the shelf in one figure."""
    import matplotlib.pyplot as plt
    from shapely import plotting

    rows = [kinBenchmarks(dof) for dof in DOFS]
    columns = max(len(row) for row in rows)
    fig, axes = plt.subplots(len(rows), columns, figsize=(3.6 * columns, 3.9 * len(rows)))
    for axesRow, benchmarks in zip(axes, rows):
        for ax in axesRow:
            ax.axis("off")
        for ax, benchmark in zip(axesRow, benchmarks):
            ax.axis("on")
            drawBenchmark(benchmark, ax)
    ax = axes[0][-1]          # free: there is no tunnel for 2 joints
    ax.axis("on")
    data = shelf()
    for geometry in data["scene"].values():
        plotting.plot_polygon(geometry, ax=ax, add_points=False, color="tab:red")
    for geometry in data["objects"].values():
        plotting.plot_polygon(geometry, ax=ax, add_points=False, color="tab:blue")
    for geometry in data["compartments"].values():
        plotting.plot_polygon(geometry, ax=ax, add_points=False, color="tab:green", alpha=0.3)
    ax.plot(0, 0, "ko")
    ax.set_xlim(-3.6, 3.8)
    ax.set_ylim(-3.6, 3.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Shelf (objects blue, compartments green)", fontsize=11)
    fig.tight_layout()
    if fileName is not None:
        fig.savefig(fileName, dpi=100, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import sys

    for dof in DOFS:
        for benchmark in kinBenchmarks(dof):
            checker = benchmark.collisionChecker
            free = [not checker.pointInCollision(q) for q in benchmark.startList + benchmark.goalList]
            print(f"{benchmark.name}: start and goals valid: {all(free)}")
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        drawOverview(sys.argv[1])
