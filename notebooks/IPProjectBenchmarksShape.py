# coding: utf-8

"""
Benchmarks with mobile robots with a shape for the project assignments of the course "Innovative Konzepte zur
Programmierung von Industrierobotern". See IP-X-2-Project-Benchmarks.ipynb.

Robots (see robotShapes): "bar" (4.0 x 0.6), "L" (3.0 x 2.1) and "square" (1.2 x 1.2). The reference point of
every robot is the origin of its geometry. A configuration is [x, y, theta], theta in [-pi, pi].

One robot (shapeBenchmarks, instances of Benchmark with a CollisionCheckerShapeRobot):

    Two gates        a gap in a vertical and a gap in a horizontal wall: the robot has to rotate between them
    Corner           a corridor with a corner, the robot has to rotate while it moves around the corner
    Pillars          the pillars of IPProjectBenchmarks.py, most orientations collide
    Two gates (L)    the same as "Two gates" with wider gaps for the L-shaped robot

Several robots (multiRobotBenchmarks, instances of MultiRobotBenchmark, no collision checker included):

    Crossing         two or three robots meet at the crossing of two corridors, the robots can pass each other
    Swap             two robots swap their places in a corridor, they can only pass each other at a bay
    Blocked goal     the goal of one robot lies on the only way of the other one

Usage:

    from IPProjectBenchmarksShape import shapeBenchmarks, multiRobotBenchmarks, twoGates, swap
    hard = twoGates(gap=0.9)
    b = swap(bay=0.5)
    b.scene, b.robots, b.startList, b.goalList      # one geometry, start and goal for every robot

    python IPProjectBenchmarksShape.py overview.png      # draws all benchmarks into one figure
"""

import math

from shapely.affinity import rotate, translate
from shapely.geometry import box
from shapely.ops import unary_union

from IPBenchmark import Benchmark
from IPEnvironmentShapeRobot import CollisionCheckerShapeRobot, ShapeRobotWithOrientation

limits = [[0.0, 22.0], [0.0, 22.0], [-math.pi, math.pi]]

robotShapes = {
    "bar": box(-2.0, -0.3, 2.0, 0.3),
    "L": unary_union([box(-1.5, -0.3, 1.5, 0.3), box(0.9, -0.3, 1.5, 1.8)]),
    "square": box(-0.6, -0.6, 0.6, 0.6),
}


def placed(geometry, configuration):
    """The geometry of a robot at the configuration [x, y, theta]."""
    x, y, theta = configuration
    return translate(rotate(geometry, theta, origin=(0.0, 0.0), use_radians=True), xoff=x, yoff=y)


def _benchmark(name, shape, scene, start, goal, description, level):
    robot = ShapeRobotWithOrientation(robotShapes[shape], limits=limits)
    checker = CollisionCheckerShapeRobot(scene, robot)
    benchmark = Benchmark(name, checker, [start], [goal], description, level)
    benchmark.shape = shape
    return benchmark


def _free(*areas):
    """Obstacle: the whole environment without the given free areas."""
    return box(0, 0, 22, 22).difference(unary_union(list(areas)))


def twoGates(shape="bar", gap=1.8):
    """A vertical wall with a gap and a horizontal wall with a gap. The bar fits through a gap only lengthwise:
    horizontally through the first one, vertically through the second one."""
    g = gap / 2
    scene = {
        "wall1_lower": box(7, 0, 8, 6 - g), "wall1_upper": box(7, 6 + g, 8, 22),
        "wall2_left": box(8, 13, 16 - g, 14), "wall2_right": box(16 + g, 13, 22, 14),
    }
    description = (f"Two gaps ({gap:.2f} wide) in walls with different directions. The robot has to rotate "
                   "between them. Without rotation there is no solution.")
    name = "Two gates" if shape == "bar" else f"Two gates ({shape})"
    return _benchmark(name, shape, scene, [3.5, 15.0, math.pi / 2], [17.0, 19.0, 0.0], description, 3)


def corner(shape="bar", width=2.2):
    """A corridor with a corner. The robot is longer than the corridor is wide."""
    scene = {"walls": _free(box(1, 3, 16 + width, 3 + width), box(16, 3, 16 + width, 21))}
    description = (f"A corridor ({width:.2f} wide) with a corner. Translation and rotation have to be "
                   "combined to get around the corner.")
    return _benchmark("Corner", shape, scene, [4.0, 3 + width / 2, 0.0], [16 + width / 2, 18.0, math.pi / 2],
                      description, 3)


def shapePillars(shape="bar"):
    """The pillars of IPProjectBenchmarks.py."""
    from IPProjectBenchmarks import pillars

    scene = pillars().collisionChecker.scene
    description = ("Round pillars on a hexagonal grid. A point robot has many ways, the robot with a shape "
                   "collides in most orientations.")
    return _benchmark("Pillars", shape, scene, [2.5, 1.2, 0.0], [19.5, 20.9, 0.0], description, 2)


shapeBenchmarks = [twoGates(), corner(), shapePillars(), twoGates("L", gap=2.6)]


class MultiRobotBenchmark(object):
    """Benchmark for several robots. A collision checker is not included.

    scene:      dict of obstacles
    robots:     list of the geometries of the robots (reference point in the origin)
    startList:  start configuration [x, y, theta] of every robot
    goalList:   goal configuration [x, y, theta] of every robot
    """

    def __init__(self, name, scene, robots, startList, goalList, description):
        self.name = name
        self.scene = scene
        self.robots = robots
        self.startList = startList
        self.goalList = goalList
        self.description = description
        self.limits = limits


def crossing(robots=2, width=3.0):
    """Two corridors crossing each other. Two robots: one in every corridor. Three robots: the third one drives
    against the first one. The corridors are wide enough for two robots next to each other."""
    w = width / 2
    scene = {"walls": _free(box(1, 11 - w, 21, 11 + w), box(11 - w, 1, 11 + w, 21))}
    starts = [[2.5, 11.0, 0.0], [11.0, 2.5, 0.0], [19.5, 11.0, 0.0]][:robots]
    goals = [[19.5, 11.0, 0.0], [11.0, 19.5, 0.0], [2.5, 11.0, 0.0]][:robots]
    description = (f"{robots} robots meet at a crossing. The direct ways collide in time, not in space: "
                   "one robot has to wait or to give way.")
    name = "Crossing" if robots == 2 else f"Crossing ({robots} robots)"
    return MultiRobotBenchmark(name, scene, [robotShapes["square"]] * robots, starts, goals, description)


def swap(bay=0.7, width=1.6):
    """Two robots swap their places in a corridor with closed ends. They can only pass each other at a bay.
    bay: position of the bay between the start of the first robot (0.0) and the start of the second one (1.0)."""
    x = 3.0 + bay * 16.0
    scene = {"walls": _free(box(2, 10, 20, 10 + width), box(x - 0.8, 10 + width, x + 0.8, 12 + width))}
    y = 10 + width / 2
    description = ("Two robots swap their places in a narrow corridor with one bay. One robot has to wait in "
                   "the bay. If the robots are planned one after the other, the order decides about success.")
    return MultiRobotBenchmark("Swap", scene, [robotShapes["square"]] * 2, [[3.0, y, 0.0], [19.0, y, 0.0]],
                               [[19.0, y, 0.0], [3.0, y, 0.0]], description)


def blockedGoal(width=1.6):
    """The first robot drives through a corridor. The second robot starts in a side room, its goal is in the
    corridor."""
    scene = {"walls": _free(box(2, 10, 20, 10 + width), box(10.2, 10 + width, 11.8, 15))}
    y = 10 + width / 2
    description = ("The goal of the second robot lies on the only way of the first one. If the second robot is "
                   "planned first and stays at its goal, there is no way left for the first one.")
    return MultiRobotBenchmark("Blocked goal", scene, [robotShapes["square"]] * 2,
                               [[3.0, y, 0.0], [11.0, 14.0, 0.0]], [[19.0, y, 0.0], [11.0, y, 0.0]], description)


multiRobotBenchmarks = [crossing(), crossing(robots=3), swap(), blockedGoal()]


def drawOverview(fileName=None):
    """All benchmarks in one figure: obstacles, robots at the start (filled) and at the goal (outline)."""
    import matplotlib.pyplot as plt
    from shapely import plotting

    colors = ["tab:blue", "tab:orange", "tab:green"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    entries = [(b.name, b.collisionChecker.scene, [robotShapes[b.shape]], b.startList, b.goalList)
               for b in shapeBenchmarks]
    entries += [(b.name, b.scene, b.robots, b.startList, b.goalList) for b in multiRobotBenchmarks]
    for ax, (name, scene, robots, starts, goals) in zip(axes.flat, entries):
        for obstacle in scene.values():
            plotting.plot_polygon(obstacle, ax=ax, add_points=False, color="tab:red")
        for geometry, start, goal, color in zip(robots, starts, goals, colors):
            plotting.plot_polygon(placed(geometry, start), ax=ax, add_points=False, color=color)
            ax.plot(*placed(geometry, goal).exterior.xy, color=color, linestyle="--")
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=11)
    fig.tight_layout()
    if fileName is not None:
        fig.savefig(fileName, dpi=100, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import sys

    for benchmark in shapeBenchmarks:
        checker = benchmark.collisionChecker
        free = [not checker.pointInCollision(q) for q in benchmark.startList + benchmark.goalList]
        print(f"{benchmark.name}: start and goal valid: {all(free)}")
    for benchmark in multiRobotBenchmarks:
        obstacles = unary_union(list(benchmark.scene.values()))
        valid = True
        for configurations in (benchmark.startList, benchmark.goalList):
            shapes = [placed(g, q) for g, q in zip(benchmark.robots, configurations)]
            valid = valid and not any(s.intersects(obstacles) for s in shapes)
            valid = valid and not any(a.intersects(b) for i, a in enumerate(shapes) for b in shapes[i + 1:])
        print(f"{benchmark.name}: start and goal valid: {valid}")
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        drawOverview(sys.argv[1])
