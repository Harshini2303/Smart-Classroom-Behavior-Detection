"""
Classify a student's behaviour from their normalised head position.

A head significantly below the shoulder line typically means the
student is slumped on the desk — i.e. sleeping.
"""


def detect_pose_behavior(nose_y, shoulder_y, margin: float = 0.0) -> str:
    """
    Parameters
    ----------
    nose_y      : float in [0..1]   — vertical position of the nose
    shoulder_y  : float in [0..1]   — average of the two shoulders
    margin      : float             — how far below the shoulder line the
                                       nose must drop before this counts as
                                       sleeping, filtering out a slight
                                       forward lean

    Returns
    -------
    "sleeping"  when the head is below the shoulder line (plus margin)
    "active"    otherwise (including when the inputs are missing)
    """
    if nose_y is None:
        return "unknown"
    if nose_y > shoulder_y + margin:
        return "sleeping"
    return "active"
