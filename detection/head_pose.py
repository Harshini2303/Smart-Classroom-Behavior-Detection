"""
MediaPipe FaceMesh-based head-pose estimator.

For each detected face we solve a 3-DoF PnP problem against a generic
face model and return the yaw (left/right rotation).  Faces whose
|yaw| exceeds ``YAW_THRESHOLD`` are flagged as ``distracted``.
"""

import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh

# Generic 3D face model (mm). Index order matches ``_LANDMARK_IDS``.
_MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),            # nose tip        [4]
    (0.0,   -330.0, -65.0),           # chin            [152]
    (-225.0, 170.0, -135.0),          # left eye corner [33]
    (225.0,  170.0, -135.0),          # right eye corner[263]
    (-150.0, -150.0, -125.0),         # left mouth      [61]
    (150.0,  -150.0, -125.0),         # right mouth     [291]
], dtype=np.float64)

_LANDMARK_IDS    = [4, 152, 33, 263, 61, 291]
YAW_THRESHOLD    = 30   # degrees of yaw before a face is considered distracted
MAX_NUM_FACES    = 6


class HeadPoseDetector:
    """Detect faces in a frame and return their estimated yaw angles."""

    def __init__(self) -> None:
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=MAX_NUM_FACES,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame):
        """
        Returns a list of ``(face_center_px, yaw_deg, is_distracted)``.

        * ``face_center_px`` — ``(x, y)`` pixel of the nose tip
        * ``yaw_deg``        — rotation around Y axis; positive = turned right
        * ``is_distracted``  — ``True`` when ``|yaw| > YAW_THRESHOLD``
        """
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return []

        focal = w
        cam_matrix = np.array(
            [[focal, 0,     w / 2],
             [0,     focal, h / 2],
             [0,     0,     1    ]], dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1))

        faces = []
        for face_lm in results.multi_face_landmarks:
            lm = face_lm.landmark
            img_pts = np.array(
                [(lm[i].x * w, lm[i].y * h) for i in _LANDMARK_IDS],
                dtype=np.float64,
            )

            ok, rvec, _ = cv2.solvePnP(
                _MODEL_POINTS, img_pts, cam_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue

            rot_mat, _ = cv2.Rodrigues(rvec)
            angles, *_ = cv2.RQDecomp3x3(rot_mat)
            yaw = angles[1]   # left/right rotation

            nose   = lm[4]
            center = (int(nose.x * w), int(nose.y * h))
            faces.append((center, yaw, abs(yaw) > YAW_THRESHOLD))

        return faces
