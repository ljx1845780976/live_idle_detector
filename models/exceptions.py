"""
直播挂机检测系统自定义异常
"""


class LiveAudioAuditException(Exception):
    """直播挂机检测系统基础异常"""
    pass


class StreamException(LiveAudioAuditException):
    """流相关异常"""
    pass


class StreamConnectionError(StreamException):
    """流连接错误"""
    pass


class StreamReadError(StreamException):
    """流读取错误"""
    pass


class StreamEndedError(StreamException):
    """流已结束"""
    pass


class StreamTimeoutError(StreamException):
    """流超时"""
    pass


class ModelException(LiveAudioAuditException):
    """模型相关异常"""
    pass


class ModelLoadError(ModelException):
    """模型加载错误"""
    pass


class ModelInferenceError(ModelException):
    """模型推理错误"""
    pass


class ModelPoolExhaustedError(ModelException):
    """模型池耗尽"""
    pass


class MonitorException(LiveAudioAuditException):
    """监控相关异常"""
    pass


class RoomAlreadyMonitoredException(MonitorException):
    """房间已在监控中"""
    def __init__(self, session_id: str):
        self.session_id = session_id
        super().__init__(f"Room {session_id} is already being monitored")


class RoomNotMonitoredException(MonitorException):
    """房间未在监控中"""
    def __init__(self, session_id: str):
        self.session_id = session_id
        super().__init__(f"Room {session_id} is not being monitored")


class ServiceCapacityExceededError(MonitorException):
    """服务容量已满"""
    def __init__(self, current_count: int, max_count: int):
        self.current_count = current_count
        self.max_count = max_count
        super().__init__(f"Service capacity exceeded: {current_count}/{max_count}")


class InvalidParameterError(LiveAudioAuditException):
    """参数错误"""
    pass


class CallbackException(LiveAudioAuditException):
    """回调相关异常"""
    pass


class CallbackFailedError(CallbackException):
    """回调失败"""
    def __init__(self, url: str, reason: str):
        self.url = url
        self.reason = reason
        super().__init__(f"Callback to {url} failed: {reason}")
