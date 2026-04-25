"""
环形缓冲区 - 存储音频数据
"""
import threading
from collections import deque
from datetime import datetime
from typing import Optional
from app.services.live_idle_detector.config import get_live_idle_detector_config

import numpy as np

SAMPLE_RATE = 16000  # 采样率 16kHz (VAD 要求)

class RingBuffer:
    """
    环形缓冲区
    
    特性：
    - 自动 FIFO，满时自动丢弃最旧数据
    - 线程安全
    - 每个元素存储 1 秒音频数据
    """
    
    def __init__(
        self,
    ):
        """
        初始化环形缓冲区
        
        """
        self.config = get_live_idle_detector_config()
        self.capacity_seconds = self.config.BUFFER_CAPACITY_SECONDS
        self.sample_rate =SAMPLE_RATE
        self.samples_per_second = SAMPLE_RATE

        # 使用 deque 实现环形缓冲区（直接存储 numpy array）
        self._buffer: deque[np.ndarray] = deque(maxlen=self.capacity_seconds)
        self._lock = threading.Lock()
        
        # 统计信息
        self._total_chunks_written = 0
        self._first_chunk_time: Optional[datetime] = None
        self._last_chunk_time: Optional[datetime] = None
    
    def append(self, audio_data: np.ndarray) -> None:
        """
        添加音频数据到缓冲区
        
        Args:
            audio_data: 音频数据 (numpy array, 1秒)
        """
        timestamp = datetime.now()
        
        with self._lock:
            self._buffer.append(audio_data)
            self._total_chunks_written += 1
            
            if self._first_chunk_time is None:
                self._first_chunk_time = timestamp
            self._last_chunk_time = timestamp
    
    def get_recent(self, seconds: int = 30) -> Optional[np.ndarray]:
        """
        获取最近 N 秒音频数据
        
        Args:
            seconds: 秒数
            
        Returns:
            音频数据 numpy array，如果数据不足则返回 None
        """
        with self._lock:
            if len(self._buffer) < seconds:
                return None
            
            # 取最近 N 个 chunk（直接是 numpy array）
            recent_chunks = list(self._buffer)[-seconds:]
            return np.concatenate(recent_chunks)
    
    def get_recent_with_timestamp(
        self,
        seconds: int = 30
    ) -> Optional[tuple[np.ndarray, datetime]]:
        """
        获取最近 N 秒音频数据及最后时间戳
        
        Args:
            seconds: 秒数
            
        Returns:
            (音频数据, 最终时间戳) 元组，如果数据不足则返回 None
        """
        with self._lock:
            if len(self._buffer) < seconds:
                return None
            
            # 取最近 N 个 chunk（直接是 numpy array）
            recent_chunks = list(self._buffer)[-seconds:]
            audio_data = np.concatenate(recent_chunks)
            
            # 使用最后写入的时间戳
            return audio_data, self._last_chunk_time
    
    def get_all(self) -> Optional[np.ndarray]:
        """获取所有缓冲区数据"""
        with self._lock:
            if len(self._buffer) == 0:
                return None
            
            return np.concatenate(list(self._buffer))
    
    def clear(self) -> None:
        """清空缓冲区"""
        with self._lock:
            self._buffer.clear()
            self._first_chunk_time = None
            self._last_chunk_time = None
    
    @property
    def length(self) -> int:
        """当前缓冲区数据长度（秒）"""
        with self._lock:
            return len(self._buffer)
    
    @property
    def is_full(self) -> bool:
        """缓冲区是否已满"""
        with self._lock:
            return len(self._buffer) >= self.capacity_seconds
    
    @property
    def is_empty(self) -> bool:
        """缓冲区是否为空"""
        with self._lock:
            return len(self._buffer) == 0
    
    @property
    def total_chunks_written(self) -> int:
        """总写入块数"""
        return self._total_chunks_written
    

    def get_stats(self) -> dict:
        """获取缓冲区统计信息"""
        with self._lock:
            return {
                "capacity_seconds": self.capacity_seconds,
                "current_length": len(self._buffer),
                "total_chunks_written": self._total_chunks_written,
                "first_chunk_time": self._first_chunk_time.isoformat() if self._first_chunk_time else None,
                "last_chunk_time": self._last_chunk_time.isoformat() if self._last_chunk_time else None,
                "is_full": len(self._buffer) >= self.capacity_seconds,
            }
