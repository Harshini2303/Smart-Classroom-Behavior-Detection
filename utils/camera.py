"""Camera capture helper.

On Windows, the DirectShow backend gives faster, more reliable
handshakes for built-in webcams.
"""

import sys

import cv2

from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


def start_camera(index: int | None = None) -> cv2.VideoCapture:
    """Open the camera at the requested resolution and return the capture object."""
    cam_index = CAMERA_INDEX if index is None else index
    backend   = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

    cap = cv2.VideoCapture(cam_index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    return cap
