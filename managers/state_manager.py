"""
状态管理器 - 管理所有直播间的监控状态
"""
import logging
import threading
from datetime import datetime
from typing import Optional, Dict, List
from ..config import get_live_idle_detector_config
from ..models import MonitorState, MonitorStatus, StreamStatus, MonitorRequest
from ..models.exceptions import RoomAlreadyMonitoredException, RoomNotMonitoredException


logger = logging.getLogger(__name__)


class StateManager:
    """
    状态管理器
    
    管理所有直播间的监控状态，提供线程安全的状态访问
    
    功能：
    - 添加/移除监控状态
    - 更新监控状态
    - 查询监控状态
    - 分页列表查询
    """
    
    def __init__(self, max_rooms: int = 500):
        """
        初始化状态管理器
        
        Args:
            max_rooms: 最大监控房间数
        """
        self.max_rooms = max_rooms
        self.config = get_live_idle_detector_config()

        # 状态存储 {session_id: MonitorState}
        self._states: Dict[str, MonitorState] = {}
        self._lock = threading.RLock()
        
        # 统计计数器（累计值，不会因为状态移除而清零）
        self._total_added = 0  # 总共添加的监控数
        self._total_removed = 0  # 总共移除的监控数
        self._total_errors = 0  # 错误次数
        self._total_idle_detected = 0  # 检测到挂机次数
    
    def add(self, request: MonitorRequest) -> MonitorState:
        """
        添加监控状态
        
        Args:
            request: 监控请求
            
        Returns:
            MonitorState
            
        Raises:
            RoomAlreadyMonitoredException: 房间已在监控中
        """
        with self._lock:
            if request.session_id in self._states:
                raise RoomAlreadyMonitoredException(request.session_id)
            
            state = MonitorState(
                session_id=request.session_id,
                stream_url=request.stream_url,
                anchor_id=request.anchor_id,
                idle_threshold=self.config.IDLE_THRESHOLD_SECONDS,
                anchor_name=request.anchor_name,
                status=MonitorStatus.MONITORING,
                stream_status=StreamStatus.PENDING,
                start_time=datetime.now()
            )
            
            self._states[request.session_id] = state
            self._total_added += 1
            logger.info(f"添加监控状态: session_id={request.session_id}")
            
            return state
    
    def remove(self, session_id: str) -> MonitorState:
        """
        移除监控状态
        
        Args:
            session_id: 房间 ID
            
        Returns:
            被移除的 MonitorState
            
        Raises:
            RoomNotMonitoredException: 房间未在监控中
        """
        with self._lock:
            if session_id not in self._states:
                raise RoomNotMonitoredException(session_id)
            
            state = self._states.pop(session_id)
            state.status = MonitorStatus.STOPPED
            self._total_removed += 1
            
            logger.info(f"移除监控状态: session_id={session_id}")
            
            return state
    
    def get(self, session_id: str) -> Optional[MonitorState]:
        """
        获取监控状态
        
        Args:
            session_id: 房间 ID
            
        Returns:
            MonitorState 或 None
        """
        with self._lock:
            return self._states.get(session_id)
    
    def get_or_raise(self, session_id: str) -> MonitorState:
        """
        获取监控状态，不存在则抛出异常
        
        Args:
            session_id: 房间 ID
            
        Returns:
            MonitorState
            
        Raises:
            RoomNotMonitoredException: 房间未在监控中
        """
        state = self.get(session_id)
        if state is None:
            raise RoomNotMonitoredException(session_id)
        return state
    
    def exists(self, session_id: str) -> bool:
        """
        检查房间是否在监控中
        
        Args:
            session_id: 房间 ID
            
        Returns:
            bool
        """
        with self._lock:
            return session_id in self._states
    
    def update_stream_status(self, session_id: str, status: StreamStatus) -> None:
        """
        更新流状态
        
        Args:
            session_id: 房间 ID
            status: 新状态
        """
        with self._lock:
            state = self._states.get(session_id)
            if state:
                old_status = state.stream_status
                state.stream_status = status
                
                # 统计误次数
                if status == StreamStatus.ERROR and old_status != StreamStatus.ERROR:
                    self._total_errors += 1
    
    def update_last_speech_time(
        self,
        session_id: str,
        last_speech_time: datetime
    ) -> None:
        """
        更新最后说话时间
        
        Args:
            session_id: 房间 ID
            last_speech_time: 最后说话时间
        """
        with self._lock:
            state = self._states.get(session_id)
            if state:
                state.last_speech_time = last_speech_time
    
    def update_idle_status(
        self,
        session_id: str,
        is_idle: bool,
        idle_start_time: Optional[datetime] = None
    ) -> None:
        """
        更新挂机状态
        
        Args:
            session_id: 房间 ID
            is_idle: 是否挂机
            idle_start_time: 挂机开始时间
        """
        with self._lock:
            state = self._states.get(session_id)
            if state:
                state.is_idle = is_idle
                state.status = MonitorStatus.IDLE if is_idle else MonitorStatus.MONITORING
                if idle_start_time:
                    state.idle_start_time = idle_start_time
    
    def increment_idle_count(self) -> None:
        """
        增加挂机告警次数
        """
        self._total_idle_detected += 1
    
    def get_all(self) -> List[MonitorState]:
        """
        获取所有监控状态
        
        Returns:
            MonitorState 列表
        """
        with self._lock:
            return list(self._states.values())
    
    def get_all_session_ids(self) -> List[str]:
        """
        获取所有房间 ID
        
        Returns:
            房间 ID 列表
        """
        with self._lock:
            return list(self._states.keys())
    
    def get_by_status(self, status: MonitorStatus) -> List[MonitorState]:
        """
        按状态查询
        
        Args:
            status: 监控状态
            
        Returns:
            MonitorState 列表
        """
        with self._lock:
            return [s for s in self._states.values() if s.status == status]
    
    def get_idle_rooms(self) -> List[MonitorState]:
        """
        获取所有挂机状态的房间
        
        Returns:
            MonitorState 列表
        """
        with self._lock:
            return [s for s in self._states.values() if s.is_idle]
    
    def list_paginated(
        self,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None
    ) -> tuple[List[MonitorState], int]:
        """
        分页查询
        
        Args:
            page: 页码（从 1 开始）
            page_size: 每页数量
            status: 过滤状态 (monitoring / idle / all)
            
        Returns:
            (MonitorState 列表, 总数)
        """
        with self._lock:
            # 过滤
            if status == "monitoring":
                items = [s for s in self._states.values() if not s.is_idle]
            elif status == "idle":
                items = [s for s in self._states.values() if s.is_idle]
            else:
                items = list(self._states.values())
            
            total = len(items)
            
            # 分页
            start = (page - 1) * page_size
            end = start + page_size
            
            return items[start:end], total
    
    @property
    def count(self) -> int:
        """当前监控房间数"""
        with self._lock:
            return len(self._states)
    
    @property
    def is_full(self) -> bool:
        """是否已达到最大容量"""
        with self._lock:
            return len(self._states) >= self.max_rooms
    
    def clear(self) -> None:
        """
        清空所有监控状态
        
        用于服务停止时批量清理
        """
        with self._lock:
            count = len(self._states)
            self._states.clear()
            logger.info(f"清空所有监控状态，共 {count} 个")
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            # 当前活跃的监控数
            current_active = sum(1 for s in self._states.values() if not s.is_idle)
            current_idle = sum(1 for s in self._states.values() if s.is_idle)
            current_connected = sum(
                1 for s in self._states.values()
                if s.stream_status == StreamStatus.CONNECTED
            )
            
            return {
                # 当前状态
                "current_total": len(self._states),
                "current_active": current_active,
                "current_idle": current_idle,
                "current_connected": current_connected,
                # 累计统计
                "total_added": self._total_added,
                "total_removed": self._total_removed,
                "total_errors": self._total_errors,
                "total_idle_detected": self._total_idle_detected,
                # 配置
                "max_rooms": self.max_rooms,
            }
