# coding: utf-8

"""
This code is part of the course "Introduction to robot path planning" (Author: Bjoern Hein).

Collision checker, which additionally returns the distance to the obstacles. Planners like the hierarchical A*
use this distance d in the work space to decide how far the robot can move without collision (for a point robot
the work space is the C-space).

License is based on Creative Commons: Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) (pls. check: http://creativecommons.org/licenses/by-nc/4.0/)
"""

import math

from shapely.geometry import Point

from IPEnvironment import CollisionChecker
from IPPerfMonitor import IPPerfMonitor


class DistanceCollisionChecker(CollisionChecker):
    """Collision checker for a point robot, which additionally returns the distance to the nearest obstacle.

    Example:

        environment = DistanceCollisionChecker(scene, limits)
        d = environment.distance([10, 15])   # the robot can move freely inside the disc with radius d
    """

    @IPPerfMonitor
    def distance(self, pos):
        """Return the distance of a configuration to the nearest obstacle.
        Free and inside limits -> distance > 0, i.e. every point closer than this distance is free of obstacles
        In collision (also on the border of an obstacle) or outside limits -> 0.0
        Without obstacles -> math.inf

        Remark: the border of the environment is no obstacle. A planner has to keep within the limits itself.
        """
        assert (len(pos) == self.getDim())
        if not self.isInLimits(pos):
            return 0.0
        point = Point(pos[0], pos[1])
        # the distance of a point inside an obstacle is 0.0
        return min((value.distance(point) for value in self.scene.values()), default=math.inf)

    def freeRange(self, pos, d=None):
        """How far every axis may move alone without collision, from the distance d at pos (computed if not given):
        the list of delta_phi_i,max. All motions with sum(|delta_phi_i| / delta_phi_i,max) <= 1 are collision-free
        (a rhombus in the C-space, the "circle" of the L1 metric).

        Point robot: the robot can move freely inside the disc with radius d around pos, so every axis may move by d.
        The rhombus with the "radius" d lies inside this disc. For a robot with joints the range follows from the
        distance decrement table (delta_phi_i,max = min_j d / s_ij, see the slides "Hierarchical A*")."""
        d = self.distance(pos) if d is None else d
        return [d] * self.getDim()

    def freeStep(self, pos, direction, d=None):
        """Which part t of the motion pos + t * direction is collision-free for sure, from the distance d at pos?
        Point robot: the motion stays inside the free disc with radius d, as long as t * |direction| <= d."""
        d = self.distance(pos) if d is None else d
        length = math.sqrt(sum(u * u for u in direction))
        return math.inf if length == 0.0 else d / length


class DistanceLineCheck(object):
    """Check of a line with the distance instead of sampling - for every collision checker with distance() and
    freeStep(): mix it in before the collision checker class (see DistanceLineCollisionChecker).

    Around every tested configuration a region is free for sure (point robot: the disc with radius d, robot with
    joints: the rhombus from the distance decrement table). This region covers a part of the line.

        1. test start and end: their free regions cover the two ends of the line
        2. test the middle of a part, which is not covered yet: in collision -> the line is in collision,
           otherwise its free region covers a piece around it and leaves (at most) two smaller parts
        3. repeat 2. for all parts, until the whole line is covered -> the line is collision-free

    Unlike the sampled line check this never misses a collision: the line is only reported as free, if it is covered
    completely by free regions. Far from obstacles few tests are needed, close to them many.

    A line running along an obstacle would need more and more tests, the closer it comes. Therefore a configuration
    closer to an obstacle than minDistance counts as collision in the line check: the line is free with at least
    this clearance.
    """

    minDistance = 0.01      # smallest accepted distance on a line
    lastLineTests = []      # protocol of the last call of checkLine(): list of (t, configuration, d, t_low, t_high)

    def checkLine(self, startPos, endPos):
        """Returns (inCollision, tests). tests: every tested configuration as (t, configuration, d, t_low, t_high) -
        the configuration lies at startPos + t * (endPos - startPos), its free region covers the line from t_low to
        t_high. In collision (or closer than minDistance): d and the covered part are 0."""
        start, end = [float(v) for v in startPos], [float(v) for v in endPos]
        direction = [b - a for a, b in zip(start, end)]
        tests = []

        def test(t):
            # tests the configuration at t; returns the half width of the part it covers (None: collision)
            pos = [a + t * u for a, u in zip(start, direction)]
            d = self.distance(pos)
            if d < self.minDistance:
                tests.append((t, pos, d, t, t))
                return None
            width = self.freeStep(pos, direction, d)
            tests.append((t, pos, d, max(0.0, t - width), min(1.0, t + width)))
            return width

        result = False
        widthStart = test(0.0)
        widthEnd = test(1.0) if widthStart is not None else None
        if widthStart is None or widthEnd is None:
            result = True
        else:
            parts = [(widthStart, 1.0 - widthEnd)]      # parts of the line, which are not covered yet
            while parts and not result:
                low, high = parts.pop(0)                # the oldest part first: the tests spread over the line
                if low >= high:
                    continue
                middle = (low + high) / 2
                width = test(middle)
                if width is None:
                    result = True
                else:
                    parts.append((low, middle - width))
                    parts.append((middle + width, high))
        self.lastLineTests = tests
        return result, tests

    @IPPerfMonitor
    def lineInCollision(self, startPos, endPos, steps=None):
        """Check a line with the distance (see the class). steps is ignored: no sampling."""
        assert (len(startPos) == self.getDim())
        assert (len(endPos) == self.getDim())
        return self.checkLine(startPos, endPos)[0]


class DistanceLineCollisionChecker(DistanceLineCheck, DistanceCollisionChecker):
    """Collision checker for a point robot, which checks lines with the distance instead of sampling them.

    Example:

        environment = DistanceLineCollisionChecker(scene, limits)
        environment.lineInCollision([1, 1], [20, 20])    # True or False, no collision is missed
        inCollision, tests = environment.checkLine([1, 1], [20, 20])   # with the tested configurations
    """
