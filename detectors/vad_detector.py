"""
VAD (Voice Activity Detection) 检测器 - 使用模型池实现并发

基于 Silero VAD 模型的人声活动检测
"""
import logging
import threading
import time
from queue import Queue, Empty
from typing import Optional
from dataclasses import dataclass

import numpy as np
import torch

from ..config import get_live_idle_detector_config
from ..models import VADResult
from ..models.exceptions import ModelLoadError, ModelPoolExhaustedError, ModelInferenceError
from silero_vad import load_silero_vad, get_speech_timestamps


logger = logging.getLogger(__name__)


@dataclass
class VADModelInstance:
    """VAD 模型实例"""
    model: torch.jit.ScriptModule
    get_speech_timestamps: callable
    instance_id: int
    created_at: float


class VADModelPool:
    """
    VAD 模型池
    
    解决高并发场景下的模型访问问题：
    - 多个模型实例并行处理
    - 自动管理模型的获取和归还
    - 支持超时控制
    
    使用方式：
        pool = VADModelPool(pool_size=4)
        result = pool.detect(audio_data)
    
    或使用上下文管理器：
        with pool.acquire() as (model, utils):
            result = utils['get_speech_timestamps'](audio, model)
    """
    
    def __init__(
        self,
        pool_size: Optional[int] = None
    ):
        """
        初始化 VAD 模型池
        
        Args:
            pool_size: 模型池大小，默认从配置获取
        """
        config = get_live_idle_detector_config()
        self.pool_size = pool_size or config.VAD_POOL_SIZE
        self.acquire_timeout = config.MODEL_ACQUIRE_TIMEOUT
        
        # 模型池队列
        self._pool: Queue[VADModelInstance] = Queue()
        self._lock = threading.Lock()
        self._initialized = False
        
        # 统计信息
        self._total_requests = 0
        self._total_wait_time = 0.0
        self._pool_exhausted_count = 0
        
        logger.info(f"VAD 模型池初始化，池大小: {self.pool_size}")
    
    def initialize(self) -> None:
        """
        初始化模型池（加载所有模型实例）
        
        注意：此方法会阻塞，建议在服务启动时调用
        """
        if self._initialized:
            logger.warning("VAD 模型池已初始化")
            return
        
        with self._lock:
            if self._initialized:
                return
            
            # 设置 PyTorch 线程数（全局设置，只需一次）
            # silero_vad 底层使用 PyTorch，限制线程数避免多线程冲突
            torch.set_num_threads(1)
            logger.info("PyTorch 线程配置: num_threads=1")
            
            logger.info(f"开始加载 VAD 模型池 (size={self.pool_size})...")
            
            for i in range(self.pool_size):
                try:
                    instance = self._create_model_instance(i)
                    self._pool.put(instance)
                    logger.info(f"  VAD 模型 {i + 1}/{self.pool_size} 加载完成")
                except Exception as e:
                    logger.error(f"  VAD 模型 {i + 1}/{self.pool_size} 加载失败: {e}")
                    raise ModelLoadError(f"Failed to load VAD model {i + 1}: {e}")
            
            self._initialized = True
            logger.info(f"VAD 模型池加载完成，共 {self.pool_size} 个实例")

    def _create_model_instance(self, instance_id: int) -> VADModelInstance:
        """
        创建单个模型实例

        Args:
            instance_id: 实例 ID

        Returns:
            VADModelInstance
        """
        # 加载 Silero VAD 模型
        model = load_silero_vad()

        return VADModelInstance(
            model=model,
            get_speech_timestamps=get_speech_timestamps,
            instance_id=instance_id,
            created_at=time.time()
        )

    def acquire(self, timeout: Optional[float] = None) -> VADModelInstance:
        """
        从池中获取一个模型实例
        
        Args:
            timeout: 超时时间（秒），默认使用配置值
            
        Returns:
            VADModelInstance
            
        Raises:
            ModelPoolExhaustedError: 池中无可用模型且超时
        """
        if not self._initialized:
            self.initialize()
        
        timeout = timeout or self.acquire_timeout
        start_time = time.time()
        
        try:
            instance = self._pool.get(timeout=timeout)
            
            wait_time = time.time() - start_time
            with self._lock:
                self._total_requests += 1
                self._total_wait_time += wait_time
            
            return instance
            
        except Empty:
            with self._lock:
                self._pool_exhausted_count += 1
            raise ModelPoolExhaustedError(
                f"VAD model pool exhausted, timeout after {timeout}s"
            )
    
    def release(self, instance: VADModelInstance) -> None:
        """
        归还模型实例到池中
        
        Args:
            instance: 模型实例
        """
        # 重置模型状态（Silero VAD 需要重置以处理新音频）
        instance.model.reset_states()
        self._pool.put(instance)
    
    def detect(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
    ) -> VADResult:
        """
        执行 VAD 检测
        
        Args:
            audio: 音频数据 (numpy array, float32, 范围 [-1, 1])
            threshold: VAD 阈值，默认 0.5

        Returns:
            VADResult
        """
        instance = self.acquire()
        
        try:
            # 转换为 torch tensor
            audio_tensor = torch.from_numpy(audio).float()
            
            # 获取语音时间戳
            speech_timestamps = instance.get_speech_timestamps(
                audio_tensor,
                instance.model,
                threshold=threshold,
            )
            
            # 判断是否有人声
            has_voice = len(speech_timestamps) > 0
            
            # 计算最后说话结束时间
            last_speech_end_time = None
            if has_voice:
                last_speech_end_time = speech_timestamps[-1]['end']

            return VADResult(
                has_voice=has_voice,
                speech_timestamps=speech_timestamps,
                last_speech_end_time=last_speech_end_time,
            )
            
        except Exception as e:
            logger.error(f"VAD 推理错误: {e}")
            raise ModelInferenceError(f"VAD inference error: {e}")
            
        finally:
            self.release(instance)
    
    def shutdown(self) -> None:
        """关闭模型池，释放资源"""
        logger.info("关闭 VAD 模型池...")
        
        with self._lock:
            while not self._pool.empty():
                try:
                    instance = self._pool.get_nowait()
                    del instance.model
                except Empty:
                    break
            
            self._initialized = False
        
        logger.info("VAD 模型池已关闭")
    
    def get_stats(self) -> dict:
        """获取模型池统计信息"""
        with self._lock:
            available = self._pool.qsize()
            avg_wait = (
                self._total_wait_time / self._total_requests
                if self._total_requests > 0 else 0
            )
            
            return {
                "pool_size": self.pool_size,
                "available": available,
                "in_use": self.pool_size - available,
                "total_requests": self._total_requests,
                "avg_wait_time_ms": avg_wait * 1000,
                "pool_exhausted_count": self._pool_exhausted_count,
                "initialized": self._initialized,
            }
    
    @property
    def available_count(self) -> int:
        """当前可用模型数量"""
        return self._pool.qsize()
    
    @property
    def is_initialized(self) -> bool:
        """是否已初始化"""
        return self._initialized


class VADDetector:
    """
    VAD 检测器（单例模式的简化封装）
    
    提供简单的 API 接口，内部使用模型池
    """
    
    _instance: Optional['VADDetector'] = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, pool_size: Optional[int] = None):
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        self._pool = VADModelPool(pool_size=pool_size)
        self._initialized = False
    
    def initialize(self) -> None:
        """初始化检测器"""
        self._pool.initialize()
        self._initialized = True
    
    def detect(self, audio: np.ndarray, **kwargs) -> VADResult:
        """执行 VAD 检测"""
        if not self._initialized:
            self.initialize()
        return self._pool.detect(audio, **kwargs)
    
    def shutdown(self) -> None:
        """关闭检测器"""
        self._pool.shutdown()
        self._initialized = False
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        return self._pool.get_stats()


# 全局单例
_global_vad_pool: Optional[VADModelPool] = None


def get_vad_pool(pool_size: Optional[int] = None) -> VADModelPool:
    """
    获取全局 VAD 模型池
    
    Args:
        pool_size: 池大小（仅在首次创建时有效）
        
    Returns:
        VADModelPool 实例
    """
    global _global_vad_pool
    
    if _global_vad_pool is None:
        _global_vad_pool = VADModelPool(pool_size=pool_size)
        _global_vad_pool.initialize()
    
    return _global_vad_pool


def shutdown_vad_pool() -> None:
    """关闭全局 VAD 模型池"""
    global _global_vad_pool
    
    if _global_vad_pool is not None:
        _global_vad_pool.shutdown()
        _global_vad_pool = None
