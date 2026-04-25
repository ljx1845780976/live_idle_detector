"""
YAMNet 音频分类器 - 使用模型池实现并发

基于 Google YAMNet 模型的音频事件分类
用于区分：Speech（说话）vs Singing（唱歌）vs Music（音乐）
"""
import logging
import threading
import time
from queue import Queue, Empty
from typing import Optional, List
from dataclasses import dataclass

import numpy as np

from ..config import get_live_idle_detector_config
from ..models import YAMNetResult, AudioClassification
from ..models.exceptions import ModelLoadError, ModelPoolExhaustedError, ModelInferenceError

logger = logging.getLogger(__name__)

# YAMNet AudioSet 类别索引
# 参考: https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet_class_map.csv
SPEECH_CLASS_IDS = {0, 1, 2, 3, 4, 5}  # Speech, Male/Female speech, Conversation, Narration, etc.
SINGING_CLASS_IDS = {132, 133, 134, 135, 137, 138, 139, 140, 141, 142,
                     147}  # Singing, Choir, etc.Music, Musical instrument, etc.


@dataclass
class YAMNetModelInstance:
    """YAMNet 模型实例"""
    model: None  # TensorFlow Hub model
    instance_id: int
    created_at: float


class YAMNetModelPool:
    """
    YAMNet 模型池
    
    解决高并发场景下的模型访问问题：
    - 多个模型实例并行处理
    - 自动管理模型的获取和归还
    - 支持超时控制
    
    使用方式：
        pool = YAMNetModelPool(pool_size=2)
        result = pool.classify(audio_data)
    """

    def __init__(
            self,
    ):
        """
        初始化 YAMNet 模型池
        """
        self.config = get_live_idle_detector_config()
        self.pool_size = self.config.YAMNET_POOL_SIZE

        # 模型池队列
        self._pool: Queue[YAMNetModelInstance] = Queue()
        self._lock = threading.Lock()
        self._initialized = False

        # 统计信息
        self._total_requests = 0
        self._total_wait_time = 0.0
        self._pool_exhausted_count = 0

        # TensorFlow 相关
        self._tf = None
        self._hub = None

        logger.info(f"YAMNet 模型池初始化，池大小: {self.pool_size}")

    def _import_tensorflow(self):
        """延迟导入 TensorFlow 并配置线程安全"""
        if self._tf is None:
            # 兼容性修复: tensorflow_hub 0.16.1 依赖已弃用的 pkg_resources
            # setuptools 71+ 移除了 pkg_resources，这里创建 mock 模块
            import sys
            if 'pkg_resources' not in sys.modules:
                from types import ModuleType
                from packaging.version import parse as parse_version
                
                pkg_resources = ModuleType('pkg_resources')
                pkg_resources.parse_version = parse_version
                sys.modules['pkg_resources'] = pkg_resources
                logger.info("已创建 pkg_resources mock 模块以兼容 tensorflow_hub")
            
            import tensorflow as tf
            import tensorflow_hub as hub
            
            # 配置 TensorFlow 线程安全
            # 限制 TensorFlow 内部并行线程数，避免多线程冲突
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(1)
            
            # 禁用 GPU（如果不需要）以减少潜在的并发问题
            # tf.config.set_visible_devices([], 'GPU')
            
            logger.info("TensorFlow 线程配置: inter_op=1, intra_op=1")
            
            self._tf = tf
            self._hub = hub

    def initialize(self) -> None:
        """
        初始化模型池（加载所有模型实例）
        
        注意：此方法会阻塞，建议在服务启动时调用
        """
        if self._initialized:
            logger.warning("YAMNet 模型池已初始化")
            return

        with self._lock:
            if self._initialized:
                return

            self._import_tensorflow()

            logger.info(f"开始加载 YAMNet 模型池 (size={self.pool_size})...")

            for i in range(self.pool_size):
                try:
                    instance = self._create_model_instance(i)
                    self._pool.put(instance)
                    logger.info(f"  YAMNet 模型 {i + 1}/{self.pool_size} 加载完成")
                except Exception as e:
                    logger.error(f"  YAMNet 模型 {i + 1}/{self.pool_size} 加载失败: {e}")
                    raise ModelLoadError(f"Failed to load YAMNet model {i + 1}: {e}")

            self._initialized = True
            logger.info(f"YAMNet 模型池加载完成，共 {self.pool_size} 个实例")

    def _create_model_instance(self, instance_id: int) -> YAMNetModelInstance:
        """
        创建单个模型实例
        
        优先从本地加载（如果配置了路径），否则从网络下载
        
        Args:
            instance_id: 实例 ID
            
        Returns:
            YAMNetModelInstance
        """

        # 优先使用本地模型路径
        local_path = self.config.YAMNET_MODEL_PATH
        if local_path:
            logger.info(f"从本地加载 YAMNet 模型: {local_path}")
            model = self._tf.saved_model.load(local_path)
        else:
            # 从网络下载（TensorFlow Hub）
            logger.info("从网络下载 YAMNet 模型...")
            model = self._hub.load('https://www.kaggle.com/models/google/yamnet/TensorFlow2/yamnet/1')

        return YAMNetModelInstance(
            model=model,
            instance_id=instance_id,
            created_at=time.time()
        )

    def acquire(self, timeout: Optional[float] = None) -> YAMNetModelInstance:
        """
        从池中获取一个模型实例
        
        Args:
            timeout: 超时时间（秒），默认使用配置值
            
        Returns:
            YAMNetModelInstance
            
        Raises:
            ModelPoolExhaustedError: 池中无可用模型且超时
        """
        if not self._initialized:
            self.initialize()

        timeout = timeout or self.config.MODEL_ACQUIRE_TIMEOUT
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
                f"YAMNet model pool exhausted, timeout after {timeout}s"
            )

    def release(self, instance: YAMNetModelInstance) -> None:
        """
        归还模型实例到池中
        
        Args:
            instance: 模型实例
        """
        self._pool.put(instance)

    def classify(
            self,
            audio: np.ndarray,
            sampling_rate: int = 16000
    ) -> YAMNetResult:
        """
        执行音频分类
        
        Args:
            audio: 音频数据 (numpy array, float32, 范围 [-1, 1], 16kHz)
            sampling_rate: 采样率，必须是 16kHz
            
        Returns:
            YAMNetResult
        """
        if sampling_rate != 16000:
            raise ValueError("YAMNet requires 16kHz audio input")

        instance = self.acquire()

        try:
            # YAMNet 推理
            # 返回: scores (frames, 521), embeddings, spectrogram
            scores, embeddings, spectrogram = instance.model(audio)
            scores = scores.numpy()

            # 计算各类别平均分数
            avg_scores = scores.mean(axis=0)

            # 获取各类别最高分
            speech_score = float(max(avg_scores[i] for i in SPEECH_CLASS_IDS if i < len(avg_scores)))
            singing_score = float(max(avg_scores[i] for i in SINGING_CLASS_IDS if i < len(avg_scores)))

            # 获取 top 类别
            top_class_id = int(avg_scores.argmax())

            # 判定分类
            # 核心原则：只要检测到说话（Speech > 阈值），就不算挂机
            # 不管背景音乐有多大声

            # 1. 首先判断是否有说话（最重要）
            has_speech = speech_score > self.config.SPEECH_THRESHOLD
            # 2. 判断是否只有唱歌（需要高于唱歌阈值，且没有检测到说话）
            has_singing = singing_score > self.config.SING_THRESHOLD and not has_speech
            # 3. 确定音频类型（用于日志显示，不影响挂机判断）
            if has_speech:
                # 有说话 → 不管有没有音乐，都算"说话"
                classification = AudioClassification.SPEECH
                if singing_score > self.config.SPEECH_SING_THRESHOLD:
                    classification = AudioClassification.SPEECH_SINGING  # 说话+背景音乐
                is_speech = True
            elif has_singing:
                # 纯唱歌（无说话）
                classification = AudioClassification.SINGING
                is_speech = False
            else:
                classification = AudioClassification.OTHER
                is_speech = False

            return YAMNetResult(
                classification=classification,
                is_speech=is_speech,
                speech_score=speech_score,
                singing_score=singing_score,
                top_class_id=top_class_id
            )

        except Exception as e:
            logger.error(f"YAMNet 推理错误: {e}")
            raise ModelInferenceError(f"YAMNet inference error: {e}")

        finally:
            self.release(instance)

    def batch_classify(
            self,
            audio_list: List[np.ndarray],
            sampling_rate: int = 16000
    ) -> List[YAMNetResult]:
        """
        批量音频分类
        
        Args:
            audio_list: 音频数据列表
            sampling_rate: 采样率
            
        Returns:
            YAMNetResult 列表
        """
        results = []
        for audio in audio_list:
            result = self.classify(audio, sampling_rate)
            results.append(result)
        return results

    def shutdown(self) -> None:
        """关闭模型池，释放资源"""
        logger.info("关闭 YAMNet 模型池...")

        with self._lock:
            while not self._pool.empty():
                try:
                    instance = self._pool.get_nowait()
                    del instance.model
                except Empty:
                    break

            self._initialized = False

        logger.info("YAMNet 模型池已关闭")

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



# 全局单例
_global_yamnet_pool: Optional[YAMNetModelPool] = None


def get_yamnet_pool() -> YAMNetModelPool:
    """
    获取全局 YAMNet 模型池
    
    Args:

    Returns:
        YAMNetModelPool 实例
    """
    global _global_yamnet_pool

    if _global_yamnet_pool is None:
        _global_yamnet_pool = YAMNetModelPool()
        _global_yamnet_pool.initialize()

    return _global_yamnet_pool


def shutdown_yamnet_pool() -> None:
    """关闭全局 YAMNet 模型池"""
    global _global_yamnet_pool

    if _global_yamnet_pool is not None:
        _global_yamnet_pool.shutdown()
        _global_yamnet_pool = None
