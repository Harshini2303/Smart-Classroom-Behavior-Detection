"""
MediaPipe-based body-pose detector.

Wraps ``mp.solutions.pose`` and exposes the pieces of information the
engine needs:
    • ``detect_pose(frame)``       — run the model, return MediaPipe results
    • ``draw_pose(frame)``         — overlay landmarks on the frame
    • ``get_nose_pixel(...)``      — convert the nose landmark to a pixel
    • ``get_head_position``        — return (nose_y, shoulder_avg_y) in [0..1]
    • ``is_phone_to_ear(...)``     — True when a wrist sits at the ear —
      the object detector rarely sees the phone itself in this pose since
      the hand and head occlude it, so this fills that blind spot.
"""

import math

import cv2
import mediapipe as mp

mp_pose     = mp.solutions.pose
mp_drawing  = mp.solutions.drawing_utils

# Wrist-to-ear distance (normalised, scaled by shoulder width) below which
# the hand is considered to be holding something at the ear. Tight on
# purpose — this should mean "cupping the ear", not "anywhere near the
# side of the head" (temple, hairline), which is easily triggered by
# scratching or resting a hand on your head.
_PHONE_TO_EAR_RATIO = 0.35

# Minimum MediaPipe landmark visibility score to trust a landmark's
# position. Below this, the point is likely out-of-frame or occluded and
# its coordinates are extrapolated guesses — not safe to measure distance
# from (e.g. shoulders often sit at/past the frame edge when the camera
# is close to the face, as in a laptop webcam).
_MIN_LANDMARK_VISIBILITY = 0.6


class PoseDetector:
    """Thin wrapper around MediaPipe Pose for reuse across frames."""

    def __init__(self) -> None:
        self.pose = mp_pose.Pose()

    def detect_pose(self, frame):
        """Run pose estimation; returns the MediaPipe results object."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.pose.process(frame_rgb)

    def draw_pose(self, frame, results) -> None:
        """Draw the skeleton overlay on the frame, if any landmarks exist."""
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
            )

    def get_nose_pixel(self, results, frame_shape):
        """Return the nose landmark as an ``(x, y)`` pixel coordinate, or ``None``."""
        if not results.pose_landmarks:
            return None
        nose = results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
        h, w = frame_shape[:2]
        return (int(nose.x * w), int(nose.y * h))

    def get_head_position(self, results):
        """Return ``(nose_y, shoulder_avg_y)`` as normalised [0..1] coords, or ``None``."""
        if not results.pose_landmarks:
            return None

        landmarks    = results.pose_landmarks.landmark
        nose         = landmarks[mp_pose.PoseLandmark.NOSE]
        left_sh      = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_sh     = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        shoulder_avg_y = (left_sh.y + right_sh.y) / 2
        return nose.y, shoulder_avg_y

    def is_phone_to_ear(self, results) -> bool:
        """
        Return True when either wrist is close to the ear on the same side —
        the classic "holding a phone to your ear" posture. Distance is
        scaled by shoulder width so it works regardless of how close the
        person is to the camera. Skips any side whose landmarks aren't
        confidently visible (e.g. shoulders sitting past the frame edge
        when the camera is close to the face) rather than measuring
        distance from an extrapolated guess.
        """
        if not results.pose_landmarks:
            return False

        lm = results.pose_landmarks.landmark

        def _dist(a, b) -> float:
            return math.hypot(a.x - b.x, a.y - b.y)

        def _visible(*points) -> bool:
            return all(p.visibility >= _MIN_LANDMARK_VISIBILITY for p in points)

        left_sh  = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        if not _visible(left_sh, right_sh):
            return False
        threshold = _dist(left_sh, right_sh) * _PHONE_TO_EAR_RATIO or 0.001

        left_wrist  = lm[mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
        left_ear    = lm[mp_pose.PoseLandmark.LEFT_EAR]
        right_ear   = lm[mp_pose.PoseLandmark.RIGHT_EAR]

        left_hit  = _visible(left_wrist, left_ear)  and _dist(left_wrist, left_ear)  < threshold
        right_hit = _visible(right_wrist, right_ear) and _dist(right_wrist, right_ear) < threshold
        return left_hit or right_hit
