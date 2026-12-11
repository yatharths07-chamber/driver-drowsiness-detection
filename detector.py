"""Real-time Computer Vision detector for Driver Drowsiness Detection.

Uses MediaPipe Face Mesh / Face Landmarker (offline local model asset or
``mp.solutions.face_mesh`` with ``refine_landmarks=True``) to extract 468+
facial landmarks, compute Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR),
render green eye/mouth contour overlays, and track blinks, yawns, and sustained
drowsiness events.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

# Standard 6-point MediaPipe Face Mesh eye landmark indices:
# [p1 (outer), p2 (upper-outer), p3 (upper-inner), p4 (inner), p5 (lower-inner), p6 (lower-outer)]
LEFT_EYE_EAR_INDICES: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_INDICES: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# Full eye contour loops for smooth green overlay rendering
LEFT_EYE_CONTOUR: Tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
)
RIGHT_EYE_CONTOUR: Tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
)

# Inner-lip landmarks for MAR calculation & outer-lip loop for green contour overlay
MOUTH_HORIZ_INDICES: Tuple[int, int] = (78, 308)
MOUTH_VERT_PAIRS: Tuple[Tuple[int, int], ...] = (
    (81, 178),
    (13, 14),
    (311, 402),
)
MOUTH_OUTER_CONTOUR: Tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185
)
MOUTH_INNER_CONTOUR: Tuple[int, ...] = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191
)


def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Compute the 2D Euclidean distance between two landmark points."""
    dx = float(p1[0]) - float(p2[0])
    dy = float(p1[1]) - float(p2[1])
    return float(np.hypot(dx, dy))


def compute_ear(points: np.ndarray, indices: Tuple[int, ...] = LEFT_EYE_EAR_INDICES) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmarks.

    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    p1, p2, p3, p4, p5, p6 = (points[idx] for idx in indices)
    vertical_1 = euclidean_distance(p2, p6)
    vertical_2 = euclidean_distance(p3, p5)
    horizontal = euclidean_distance(p1, p4)
    if horizontal <= 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def compute_mar(points: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio (MAR) from inner-lip MediaPipe landmarks.

    MAR = (||p81 - p178|| + ||p13 - p14|| + ||p311 - p402||) / (3 * ||p78 - p308||)
    """
    left_corner = points[MOUTH_HORIZ_INDICES[0]]
    right_corner = points[MOUTH_HORIZ_INDICES[1]]
    horizontal = euclidean_distance(left_corner, right_corner)
    if horizontal <= 1e-6:
        return 0.0

    vertical_sum = sum(
        euclidean_distance(points[top], points[bottom])
        for top, bottom in MOUTH_VERT_PAIRS
    )
    return vertical_sum / (len(MOUTH_VERT_PAIRS) * horizontal)


@dataclass
class FrameAnalysis:
    """Per-frame detection output consumed by the Streamlit dashboard."""

    annotated_frame_rgb: np.ndarray
    face_detected: bool
    ear: float
    left_ear: float
    right_ear: float
    mar: float
    is_drowsy: bool
    is_yawning: bool
    drowsy_duration_sec: float
    consecutive_drowsy_frames: int
    blink_count: int
    yawn_count: int
    ear_history: List[float] = field(default_factory=list)


class DrowsinessTracker:
    """Stateful temporal tracker for eye blinks, yawns, and drowsiness alarms."""

    def __init__(self, history_len: int = 100) -> None:
        self.ear_history: Deque[float] = deque(maxlen=history_len)
        self.blink_count: int = 0
        self.yawn_count: int = 0
        self.consecutive_drowsy_frames: int = 0
        self._drowsy_start_time: Optional[float] = None
        self._yawn_start_time: Optional[float] = None
        self._eye_closed_frames: int = 0
        self._mouth_open_frames: int = 0
        self._yawn_counted_in_episode: bool = False

    def reset(self) -> None:
        """Reset all counters and temporal buffers."""
        self.ear_history.clear()
        self.blink_count = 0
        self.yawn_count = 0
        self.consecutive_drowsy_frames = 0
        self._drowsy_start_time = None
        self._yawn_start_time = None
        self._eye_closed_frames = 0
        self._mouth_open_frames = 0
        self._yawn_counted_in_episode = False

    def update(
        self,
        ear: Optional[float],
        mar: Optional[float],
        ear_threshold: float,
        time_threshold_sec: float,
        mar_threshold: float,
    ) -> Tuple[bool, bool, float]:
        """Update temporal metrics and return ``(is_drowsy, is_yawning, drowsy_duration_sec)``."""
        now = time.monotonic()

        if ear is None or mar is None:
            self._drowsy_start_time = None
            self._yawn_start_time = None
            self.consecutive_drowsy_frames = 0
            self._eye_closed_frames = 0
            self._mouth_open_frames = 0
            self._yawn_counted_in_episode = False
            return False, False, 0.0

        self.ear_history.append(float(ear))

        # Eye closure & blink detection
        if ear < ear_threshold:
            self._eye_closed_frames += 1
            self.consecutive_drowsy_frames += 1
            if self._drowsy_start_time is None:
                self._drowsy_start_time = now
            eye_drowsy_sec = now - self._drowsy_start_time
        else:
            if self._eye_closed_frames >= 2:
                self.blink_count += 1
            self._eye_closed_frames = 0
            self.consecutive_drowsy_frames = 0
            self._drowsy_start_time = None
            eye_drowsy_sec = 0.0

        # Yawn detection
        is_yawning = mar > mar_threshold
        if is_yawning:
            self._mouth_open_frames += 1
            if self._yawn_start_time is None:
                self._yawn_start_time = now
            yawn_sec = now - self._yawn_start_time
            if self._mouth_open_frames >= 4 and not self._yawn_counted_in_episode:
                self.yawn_count += 1
                self._yawn_counted_in_episode = True
        else:
            self._mouth_open_frames = 0
            self._yawn_start_time = None
            self._yawn_counted_in_episode = False
            yawn_sec = 0.0

        drowsy_duration_sec = max(eye_drowsy_sec, yawn_sec)
        is_drowsy = drowsy_duration_sec >= time_threshold_sec
        return is_drowsy, is_yawning, drowsy_duration_sec


class FaceMeshDrowsinessDetector:
    """Offline MediaPipe Face Mesh / Face Landmarker drowsiness detector."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.tracker = DrowsinessTracker(history_len=100)
        self._backend: str = ""
        self._face_mesh = None
        self._face_landmarker = None
        self._last_timestamp_ms: int = 0

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._backend = "solutions"
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Offline FaceLandmarker model file not found at: {self.model_path}"
                )
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            )

            self._backend = "tasks"
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._face_landmarker = FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None
        if self._face_landmarker is not None:
            self._face_landmarker.close()
            self._face_landmarker = None

    def _extract_landmarks(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Return ``(N, 2)`` pixel coordinates for the primary detected face."""
        height, width = frame_rgb.shape[:2]

        if self._backend == "solutions":
            results = self._face_mesh.process(frame_rgb)
            if not results.multi_face_landmarks:
                return None
            face_landmarks = results.multi_face_landmarks[0].landmark
            return np.array(
                [(lm.x * width, lm.y * height) for lm in face_landmarks],
                dtype=np.float32,
            )

        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self._face_landmarker.detect_for_video(mp_image, now_ms)
        if not results.face_landmarks:
            return None
        face_landmarks = results.face_landmarks[0]
        return np.array(
            [(lm.x * width, lm.y * height) for lm in face_landmarks],
            dtype=np.float32,
        )

    @staticmethod
    def _draw_overlays(
        frame_bgr: np.ndarray,
        points: Optional[np.ndarray],
        ear: Optional[float],
        mar: Optional[float],
        is_drowsy: bool,
    ) -> np.ndarray:
        """Render green eye/mouth contour overlays and status HUD onto BGR frame."""
        annotated = frame_bgr.copy()
        contour_color = (0, 255, 0)  # Green BGR

        if points is not None:
            for loop in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR, MOUTH_OUTER_CONTOUR, MOUTH_INNER_CONTOUR):
                pts = np.round(points[list(loop)]).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=True, color=contour_color, thickness=1, lineType=cv2.LINE_AA)

            # Highlight the 6-point EAR vertices and MAR vertices
            for idx in (*LEFT_EYE_EAR_INDICES, *RIGHT_EYE_EAR_INDICES, *MOUTH_HORIZ_INDICES):
                cx, cy = int(round(points[idx][0])), int(round(points[idx][1]))
                cv2.circle(annotated, (cx, cy), 2, (0, 255, 128), -1, lineType=cv2.LINE_AA)

        # Compact HUD bar on video
        if points is None:
            banner_text = "NO FACE DETECTED"
            banner_bg = (55, 65, 81)
        elif is_drowsy:
            banner_text = f"DROWSINESS DETECTED! | EAR: {ear:.2f} | MAR: {mar:.2f}"
            banner_bg = (0, 0, 210)
        else:
            banner_text = f"ALERT - SAFE | EAR: {ear:.2f} | MAR: {mar:.2f}"
            banner_bg = (0, 150, 40)

        cv2.rectangle(annotated, (10, 10), (annotated.shape[1] - 10, 46), banner_bg, -1)
        cv2.putText(
            annotated,
            banner_text,
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        ear_threshold: float = 0.23,
        time_threshold_sec: float = 2.0,
        mar_threshold: float = 0.60,
    ) -> FrameAnalysis:
        """Process one BGR webcam frame and return metrics + annotated RGB image."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        points = self._extract_landmarks(frame_rgb)

        if points is None:
            is_drowsy, is_yawning, drowsy_sec = self.tracker.update(
                ear=None,
                mar=None,
                ear_threshold=ear_threshold,
                time_threshold_sec=time_threshold_sec,
                mar_threshold=mar_threshold,
            )
            annotated_bgr = self._draw_overlays(frame_bgr, None, None, None, False)
            return FrameAnalysis(
                annotated_frame_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                face_detected=False,
                ear=0.0,
                left_ear=0.0,
                right_ear=0.0,
                mar=0.0,
                is_drowsy=is_drowsy,
                is_yawning=is_yawning,
                drowsy_duration_sec=drowsy_sec,
                consecutive_drowsy_frames=self.tracker.consecutive_drowsy_frames,
                blink_count=self.tracker.blink_count,
                yawn_count=self.tracker.yawn_count,
                ear_history=list(self.tracker.ear_history),
            )

        left_ear = compute_ear(points, LEFT_EYE_EAR_INDICES)
        right_ear = compute_ear(points, RIGHT_EYE_EAR_INDICES)
        ear = (left_ear + right_ear) / 2.0
        mar = compute_mar(points)

        is_drowsy, is_yawning, drowsy_sec = self.tracker.update(
            ear=ear,
            mar=mar,
            ear_threshold=ear_threshold,
            time_threshold_sec=time_threshold_sec,
            mar_threshold=mar_threshold,
        )
        annotated_bgr = self._draw_overlays(frame_bgr, points, ear, mar, is_drowsy)

        return FrameAnalysis(
            annotated_frame_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
            face_detected=True,
            ear=ear,
            left_ear=left_ear,
            right_ear=right_ear,
            mar=mar,
            is_drowsy=is_drowsy,
            is_yawning=is_yawning,
            drowsy_duration_sec=drowsy_sec,
            consecutive_drowsy_frames=self.tracker.consecutive_drowsy_frames,
            blink_count=self.tracker.blink_count,
            yawn_count=self.tracker.yawn_count,
            ear_history=list(self.tracker.ear_history),
        )
