"""检测器模块"""
from .vad_detector import (
    VADModelPool,
    VADDetector,
    VADModelInstance,
    get_vad_pool,
    shutdown_vad_pool,
)
from .yamnet_classifier import (
    YAMNetModelPool,
    YAMNetModelInstance,
    get_yamnet_pool,
    shutdown_yamnet_pool,
    SPEECH_CLASS_IDS,
    SINGING_CLASS_IDS,
)
from .idle_detector import IdleDetector

__all__ = [
    # VAD
    "VADModelPool",
    "VADDetector",
    "VADModelInstance",
    "get_vad_pool",
    "shutdown_vad_pool",
    # YAMNet
    "YAMNetModelPool",
    "YAMNetModelInstance",
    "get_yamnet_pool",
    "shutdown_yamnet_pool",
    "SPEECH_CLASS_IDS",
    "SINGING_CLASS_IDS",
    # Idle
    "IdleDetector",
    # Process Pool
]
