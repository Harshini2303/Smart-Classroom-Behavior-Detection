"""Pure-Python spatial helpers used by the engine to fuse detections."""

import math


def get_center(box):
    """Return the ``(x, y)`` centre of a bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def distance(c1, c2) -> float:
    """Euclidean distance between two points in pixel space."""
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)


def find_nearest_person_id(point, tracked_persons, max_dist: int = 200):
    """Return the id of the person closest to ``point`` (within ``max_dist`` px)."""
    nearest_id = None
    min_dist   = float("inf")
    for pid, pdata in tracked_persons.items():
        d = distance(point, pdata["center"])
        if d < min_dist and d < max_dist:
            min_dist   = d
            nearest_id = pid
    return nearest_id


def find_persons_in_fight_box(fight_box, tracked_persons):
    """
    Return the ids of the people participating in a fight.

    If a single person lies inside the fight box, the second closest
    person to the box centre is included so we can label both fighters.
    """
    fx1, fy1, fx2, fy2 = fight_box
    inside = [
        pid for pid, p in tracked_persons.items()
        if fx1 <= p["center"][0] <= fx2 and fy1 <= p["center"][1] <= fy2
    ]
    if len(inside) < 2:
        fight_center = ((fx1 + fx2) // 2, (fy1 + fy2) // 2)
        sorted_p = sorted(
            tracked_persons.items(),
            key=lambda x: distance(x[1]["center"], fight_center),
        )
        inside = [pid for pid, _ in sorted_p[: min(2, len(sorted_p))]]
    return inside
