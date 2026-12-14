# coding: utf-8

"""
Benchmarks for the project assignments of the course "Innovative Konzepte zur Programmierung von
Industrierobotern". See IP-X-2-Project-Benchmarks.ipynb.

All benchmarks are for a 2D point robot and use the limits of IPTestSuite.py. Every benchmark is built by a
function with parameters, so that the difficulty can be varied (e.g. the width of a passage). The list
projectBenchmarks holds one instance of every benchmark with its default parameters.

Each benchmark stresses one property of a planner:

    Airlock          two narrow passages in a row, the second one is not visible from the first one
    Short or wide    a short way through a narrow slot or a long way through a wide opening
    Double trap      start and goal are both enclosed, the openings point away from each other
    Comb             one long winding corridor, the path has to change its direction many times
    Spiral           the way out of a spiral, start and goal are close, the path is long
    Pillars          open, but cluttered: many ways of similar quality, most long edges collide
    Rubble           irregular obstacles of different size and orientation
    Workshop         several stations in separate cells (goalList holds all stations, for roundtrips)
    Maze             mazes of IPMaze.py with a fixed seed
    Vault            not solvable: the goal is enclosed completely

The list roundtripBenchmarks holds benchmarks with several goals (stations) for roundtrips, see roundtrip().

Usage:

    from IPProjectBenchmarks import projectBenchmarks, airlock
    hard = airlock(gap=0.4)

    python IPProjectBenchmarks.py overview.png      # draws all benchmarks into one figure
"""

import math
import random

from shapely.geometry import LineString, Point, box
from shapely.affinity import rotate

from IPBenchmark import Benchmark, clearance, levelFromClearance
from IPEnvironment import CollisionChecker
from IPMaze import mazeBenchmark

limits = [[0.0, 22.0], [0.0, 22.0]]


def _wall(points, thickness):
    """Wall along the given points, flat ends: the openings are exactly as wide as given by the points."""
    return LineString(points).buffer(thickness / 2, cap_style="flat", join_style="mitre")


def _benchmark(name, scene, startList, goalList, description):
    """Benchmark with the level derived from its clearance (see IPBenchmark.py), unsolvable: level 4."""
    benchmark = Benchmark(name, CollisionChecker(scene, limits), startList, goalList, description, 4)
    benchmark.level = levelFromClearance(clearance(benchmark))
    return benchmark


def airlock(gap=1.0, thickness=1.0):
    """Two walls with one opening each. The openings are far apart in y, the chamber between the walls has to
    be crossed completely."""
    x1, x2, y1, y2 = 7.0, 15.0, 16.5, 5.5
    t, g = thickness / 2, gap / 2
    scene = {
        "wall1_lower": box(x1 - t, 0, x1 + t, y1 - g), "wall1_upper": box(x1 - t, y1 + g, x1 + t, 22),
        "wall2_lower": box(x2 - t, 0, x2 + t, y2 - g), "wall2_upper": box(x2 - t, y2 + g, x2 + t, 22),
    }
    description = (f"Two narrow passages ({gap:.2f} wide) in a row. A planner needs configurations in both "
                   "passages and a connection through the chamber between them.")
    return _benchmark("Airlock", scene, [[3, 4]], [[19, 18]], description)


def shortOrWide(slot=0.6, opening=4.0):
    """A thick wall with a narrow slot close to start and goal and a wide opening far away."""
    scene = {
        "wall_left": box(0, 9, 5.0, 13),
        "wall_right": box(5.0 + slot, 9, 22 - opening, 13),
    }
    description = (f"Two ways: a short one through a slot ({slot:.2f} wide, 4 long) and a long one through an "
                   f"opening ({opening:.1f} wide). Finding a path is easy, finding the short one is not.")
    return _benchmark("Short or wide", scene, [[4, 3]], [[4, 19]], description)


def doubleTrap(thickness=1.0):
    """Start and goal are each enclosed on three sides, the openings point away from each other."""
    scene = {
        "trap_start": _wall([(3, 10), (10, 10), (10, 3), (3, 3)], thickness),
        "trap_goal": _wall([(19, 12), (12, 12), (12, 19), (19, 19)], thickness),
    }
    description = ("Start and goal are both inside a trap, which is open on the side away from the other one. "
                   "The direct connection is blocked twice, also for a planner growing from both sides.")
    return _benchmark("Double trap", scene, [[7, 6.5]], [[15, 15.5]], description)


def comb(teeth=6, thickness=0.6, opening=5.0):
    """Walls reaching alternately from the lower and from the upper border: one winding corridor."""
    spacing = 18.0 / teeth
    scene = {}
    for i in range(teeth):
        x = 4.0 + i * spacing
        if i % 2 == 0:
            scene[f"tooth{i}"] = box(x - thickness / 2, 0, x + thickness / 2, 22 - opening)
        else:
            scene[f"tooth{i}"] = box(x - thickness / 2, opening, x + thickness / 2, 22)
    xGoal = 4.0 + (teeth - 1) * spacing + (22 - 4.0 - (teeth - 1) * spacing) / 2 + thickness / 4
    yGoal = 20 if teeth % 2 == 0 else 2
    description = (f"A corridor winding around {teeth} walls. The path is long and changes its direction "
                   f"{teeth} times, shortcuts are hardly possible.")
    return _benchmark("Comb", scene, [[2, 2]], [[xGoal, yGoal]], description)


def spiral(thickness=0.8):
    """A spiral wall, the start is in its center."""
    points = [(3, 19), (19, 19), (19, 3), (3, 3), (3, 15), (15, 15), (15, 7), (7, 7), (7, 11), (11, 11)]
    scene = {"spiral": _wall(points, thickness)}
    description = ("The way out of a spiral. Start and goal are not far apart, but the only path runs through "
                   "the whole spiral.")
    return _benchmark("Spiral", scene, [[11, 9]], [[1.3, 1.5]], description)


def pillars(radius=0.6, spacing=2.75):
    """Round pillars on a hexagonal grid."""
    scene = {}
    row, y = 0, 3.0
    while y <= 19.0 + 1e-9:
        x = 3.0 + (spacing / 2 if row % 2 else 0.0)
        while x <= 19.0 + 1e-9:
            scene[f"pillar{len(scene)}"] = Point(x, y).buffer(radius)
            x += spacing
        y += spacing * math.sqrt(3) / 2
        row += 1
    description = (f"{len(scene)} pillars (radius {radius:.2f}). There are many ways of similar length, "
                   "but most long connections collide.")
    return _benchmark("Pillars", scene, [[1, 1]], [[21, 21]], description)


def rubble(number=28, seed=4):
    """Rectangles of random size, position and orientation. The same seed gives the same scene."""
    generator = random.Random(seed)
    start, goal = [1.5, 1.5], [20.5, 20.5]
    scene = {}
    while len(scene) < number:
        x, y = generator.uniform(1, 21), generator.uniform(1, 21)
        w, h = generator.uniform(1.5, 5.0), generator.uniform(0.5, 1.2)
        obstacle = rotate(box(x - w / 2, y - h / 2, x + w / 2, y + h / 2), generator.uniform(0, 180))
        if obstacle.distance(Point(start)) > 1.0 and obstacle.distance(Point(goal)) > 1.0:
            scene[f"block{len(scene)}"] = obstacle
    description = (f"{number} rectangles of different size and orientation (seed {seed}): passages of very "
                   "different width, dead ends and several alternative ways.")
    return _benchmark("Rubble", scene, [start], [goal], description)


def workshop(thickness=0.6):
    """Five stations, each in a cell with one opening, around a block in the middle. goalList holds all
    stations: a roundtrip has to visit every one of them."""
    scene = {
        "cell_A": _wall([(1.5, 9), (1.5, 5), (5.5, 5), (5.5, 9)], thickness),          # open to the top
        "cell_B": _wall([(1.5, 13), (5.5, 13), (5.5, 17), (1.5, 17)], thickness),      # open to the left
        "cell_C": _wall([(9, 20), (9, 16.5), (13, 16.5), (13, 20)], thickness),        # open to the top
        "cell_D": _wall([(20.5, 13), (16.5, 13), (16.5, 17), (20.5, 17)], thickness),  # open to the right
        "cell_E": _wall([(16.5, 5), (16.5, 9), (20.5, 9), (20.5, 5)], thickness),      # open to the bottom
        "block": box(8.5, 8, 13.5, 13),
    }
    stations = [[3.5, 7], [3.5, 15], [11, 18.5], [18.5, 15], [18.5, 7]]
    description = ("A depot and five stations in cells with openings in different directions. Stations, which "
                   "are close to each other, are not necessarily connected by a short path.")
    return _benchmark("Workshop", scene, [[11, 1.5]], stations, description)


def vault(thickness=1.0):
    """Not solvable: the goal is enclosed completely."""
    scene = {
        "vault": box(13, 13, 19, 19).difference(box(13 + thickness, 13 + thickness, 19 - thickness, 19 - thickness)),
        "block1": box(4, 8, 9, 10),
        "block2": box(8, 15, 10, 20),
    }
    description = ("Not solvable, the goal is enclosed completely. A planner has to stop and report the "
                   "failure, it cannot prove that there is no path.")
    return _benchmark("Vault (unsolvable)", scene, [[3, 3]], [[16, 16]], description)


def mazes():
    """Two mazes of IPMaze.py: one with exactly one way, one with several ways."""
    return [mazeBenchmark(rows=6, cols=6, cellSize=3.0, seed=3),
            mazeBenchmark(rows=8, cols=8, cellSize=2.5, seed=7, extraOpenings=4)]


projectBenchmarks = [airlock(), shortOrWide(), doubleTrap(), comb(), spiral(), pillars(), rubble(), workshop(),
                     *mazes(), vault()]


def roundtrip(benchmark, number, seed=1, distance=0.5, spacing=3.0):
    """The same scene and start as the given benchmark, the goals are replaced by number stations for a
    roundtrip. The stations are drawn randomly (the same seed gives the same stations): they can be reached
    from the start, their distance to the obstacles is at least distance, to each other at least spacing."""
    from IPBenchmark import freeSpace

    checker, start = benchmark.collisionChecker, benchmark.startList[0]
    free = freeSpace(checker)
    reachable = min(getattr(free, "geoms", [free]), key=lambda geometry: geometry.distance(Point(start)))
    area = reachable.intersection(freeSpace(checker, distance))
    (xMin, xMax), (yMin, yMax) = checker.getEnvironmentLimits()
    generator = random.Random(seed)
    stations = []
    for _ in range(100000):
        q = [round(generator.uniform(xMin + distance, xMax - distance), 2),
             round(generator.uniform(yMin + distance, yMax - distance), 2)]
        if area.covers(Point(q)) and all(math.dist(q, other) >= spacing for other in stations + [start]):
            stations.append(q)
            if len(stations) == number:
                break
    else:
        raise ValueError("not enough stations found, reduce number, distance or spacing")
    description = f"Roundtrip with {number} stations (seed {seed}). " + benchmark.description
    return Benchmark(f"{benchmark.name} ({number} stations)", checker, [start], stations, description,
                     benchmark.level)


roundtripBenchmarks = [workshop(), roundtrip(pillars(), 8), roundtrip(rubble(), 6), roundtrip(comb(), 5),
                       roundtrip(mazes()[1], 6)]


def drawOverview(benchmarks, fileName=None, columns=4):
    """All benchmarks in one figure: obstacles, start (green) and goals (red)."""
    import matplotlib.pyplot as plt

    rows = math.ceil(len(benchmarks) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4.3 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, benchmark in zip(axes.flat, benchmarks):
        ax.axis("on")
        benchmark.collisionChecker.drawObstacles(ax)
        for q in benchmark.startList:
            ax.plot(q[0], q[1], "o", color="tab:green", markersize=9)
        for q in benchmark.goalList:
            ax.plot(q[0], q[1], "o", color="tab:red", markersize=9)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        c = clearance(benchmark)
        ax.set_title(f"{benchmark.name}\nclearance {c:.2f}, level {benchmark.level}", fontsize=11)
    fig.tight_layout()
    if fileName is not None:
        fig.savefig(fileName, dpi=110, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import sys

    from IPBenchmark import validateBenchmark

    for benchmark in projectBenchmarks + roundtripBenchmarks[1:]:
        print(benchmark.name)
        validateBenchmark(benchmark)
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        drawOverview(projectBenchmarks, sys.argv[1])
    if len(sys.argv) > 2:
        drawOverview(roundtripBenchmarks, sys.argv[2], columns=5)
