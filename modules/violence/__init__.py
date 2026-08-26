"""
modules/violence/__init__.py

Public entry points for the P2 rule-based violence detection package.
Import from here elsewhere in the app, e.g.:

    from modules.violence import P2Detector, predict_live, VPDWorker
"""

from .detector_p2 import P2Detector, P2Prediction, predict_live
from .pose_detector import PoseDetector, PoseDetectorError, get_pose_detector
from .violence_rules import ViolenceRuleEngine
from .fpss import FPSSGate
from .vpd_worker import VPDWorker
from .event_logger import VPDEventLogger

__all__ = [
    "P2Detector",
    "P2Prediction",
    "predict_live",
    "PoseDetector",
    "PoseDetectorError",
    "get_pose_detector",
    "ViolenceRuleEngine",
    "FPSSGate",
    "VPDWorker",
    "VPDEventLogger",
]