"""
监控服务 - 直播挂机检测核心服务

整合所有组件，提供完整的直播挂机检测功能
"""
# ============================================================
# 重要：在导入任何可能触发 TensorFlow/PyTorch 的模块之前配置线程
# 这是防止多线程并发导致 SIGSEGV 崩溃的关键
# ============================================================
import os

from app.services.live_idle_detector import MonitorStatus

# 完全禁用 GPU（避免 CUDA 初始化错误）
os.environ['CUDA_VISIBLE_DEVICES'] = ''
# 禁用 TensorFlow 的并行线程（防止多线程冲突）
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
# 禁用 oneDNN 优化（消除数值差异警告）
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# 减少 TensorFlow 日志（0=all, 1=no INFO, 2=no WARNING, 3=no ERROR）
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# 禁用 TensorFlow Hub 的进度条
os.environ['TFHUB_DOWNLOAD_PROGRESS'] = '0'

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional, Dict

from app.services.live_idle_detector.config import get_live_idle_detector_config
from app.services.live_idle_detector.models import (
    MonitorRequest,
    MonitorState,
    StreamStatus,
    ApiResponse,
)
from app.services.live_idle_detector.core import RingBuffer, StreamReader
from app.services.live_idle_detector.detectors import (
    VADModelPool, YAMNetModelPool, IdleDetector
)
from app.services.live_idle_detector.managers import StateManager, CallbackManager, PersistenceManager


logger = logging.getLogger(__name__)


class MonitorTask:
    """
    单个直播间的监控任务
    
    包含流读取器、环形缓冲区和检测定时器
    """
    
    def __init__(
        self,
        state: MonitorState,
        ring_buffer: RingBuffer,
        stream_reader: StreamReader
    ):
        self.state = state
        self.ring_buffer = ring_buffer
        self.stream_reader = stream_reader
        self.last_detection_time: Optional[datetime] = None


class LiveAudioAuditService:
    """
    直播挂机检测服务
    
    核心服务类，整合所有组件：
    - 状态管理器
    - 回调管理器
    - VAD 模型池
    - YAMNet 模型池
    - 流读取器
    - 挂机检测器
    
    使用方式：
        service = LiveAudioAuditService()
        service.start()
        
        service.start_monitor(request)
        service.stop_monitor(session_id)
        
        service.stop()
    """
    
    def __init__(self):
        """
        初始化服务
        """
        self.config = get_live_idle_detector_config()
        
        # 核心组件
        self._state_manager = StateManager(max_rooms=self.config.MAX_STREAMS)
        self._callback_manager = CallbackManager()
        self._persistence_manager: Optional[PersistenceManager] = None
        
        # 模型池（延迟初始化，线程池模式使用）
        self._vad_pool: Optional[VADModelPool] = None
        self._yamnet_pool: Optional[YAMNetModelPool] = None
        self._idle_detector: Optional[IdleDetector] = None
        
        # 监控任务 {session_id: MonitorTask}
        self._tasks: Dict[str, MonitorTask] = {}
        self._tasks_lock = threading.Lock()
        
        # 检测线程池
        self._detection_executor: Optional[ThreadPoolExecutor] = None
        
        # 定时检测线程
        self._detection_thread: Optional[threading.Thread] = None
        self._running = False
        
        # 统计信息
        self._start_time: Optional[datetime] = None
    
    def start(self) -> None:
        """启动服务"""
        if self._running:
            logger.warning("服务已在运行")
            return
        
        logger.info("正在启动直播挂机检测服务...")
        
        # 初始化 Redis 持久化管理器
        self._init_persistence_manager()

        # 初始化模型池
        logger.info("初始化 VAD 模型池...")
        self._vad_pool = VADModelPool()
        self._vad_pool.initialize()

        logger.info("初始化 YAMNet 模型池...")
        self._yamnet_pool = YAMNetModelPool()
        self._yamnet_pool.initialize()

        # 初始化挂机检测器
        self._idle_detector = IdleDetector(
            vad_pool=self._vad_pool,
            yamnet_pool=self._yamnet_pool,
        )
        # 启动检测线程池（用于调度检测任务）
        self._detection_executor = ThreadPoolExecutor(
            max_workers=self.config.DETECTION_THREADS
        )
        
        # 启动定时检测线程
        self._running = True
        self._start_time = datetime.now()
        self._detection_thread = threading.Thread(
            target=self._detection_loop,
            daemon=True
        )
        self._detection_thread.start()
        
        # 从 Redis 恢复之前的监控
        self._restore_monitors()
        
        logger.info("直播挂机检测服务启动完成")
    
    def _init_persistence_manager(self) -> None:
        """初始化 Redis 持久化管理器（使用全局 RedisClient）"""
        try:
            from app.infra.database.redis_client import get_redis_client
            
            # 使用全局 RedisClient
            redis_client = get_redis_client()
            
            # 测试连接
            if not redis_client.test_connection():
                raise RuntimeError("Redis connection test failed")
            
            self._persistence_manager = PersistenceManager(
                redis_client,
                detection_interval=self.config.DETECTION_INTERVAL_SECONDS,
            )
            self._persistence_manager.start_heartbeat()
            logger.info("Redis 持久化管理器初始化成功（使用全局 RedisClient）")
            
        except ImportError as e:
            logger.warning(f"Redis 模块未安装，持久化功能不可用: {e}")
            self._persistence_manager = PersistenceManager(None)
        except Exception as e:
            logger.error(f"Redis 初始化失败: {e}，持久化功能不可用")
            self._persistence_manager = PersistenceManager(None)

    def _restore_monitors(self) -> None:
        """
        从 Redis 恢复之前的监控
        
        包含延迟重试机制：如果首次恢复时有 session 因 owner pod 心跳仍存活被跳过
        （K8s 滚动更新时新 pod 先于旧 pod 完全停止），会在心跳 TTL 过期后自动重试认领。
        """
        if not self._persistence_manager or not self._persistence_manager.enabled:
            return

        self._do_restore()
        
        # 如果有因 owner 心跳存活而被跳过的 session，启动延迟重试
        skipped = self._persistence_manager.last_skipped_alive_count
        if skipped > 0:
            retry_delay = PersistenceManager.HEARTBEAT_TTL + 5
            logger.info(
                f"有 {skipped} 个 session 因 owner pod 心跳存活被跳过，"
                f"将在 {retry_delay}s 后重试认领（等待旧 pod 心跳过期）"
            )
            retry_thread = threading.Thread(
                target=self._delayed_restore_retry,
                args=(retry_delay,),
                daemon=True,
            )
            retry_thread.start()
    
    def _delayed_restore_retry(self, delay: float) -> None:
        """延迟重试恢复被跳过的 session"""
        time.sleep(delay)
        
        if not self._running:
            logger.info("服务已停止，取消延迟重试恢复")
            return
        
        logger.info("开始延迟重试恢复（旧 pod 心跳应已过期）...")
        self._do_restore()
        
        skipped = self._persistence_manager.last_skipped_alive_count
        if skipped > 0:
            logger.warning(
                f"延迟重试后仍有 {skipped} 个 session 被跳过（owner pod 仍然存活），"
                f"这些 session 将保留在 Redis 中等待下次恢复"
            )

    def _do_restore(self) -> int:
        """
        执行实际的监控恢复逻辑
        
        Returns:
            成功恢复的监控数量
        """
        requests = self._persistence_manager.get_all()
        if not requests:
            logger.info("没有需要恢复的监控")
            return 0

        # 计算当前剩余容量
        current_count = len(self._tasks)
        max_streams = self.config.MAX_STREAMS
        available = max_streams - current_count
        
        if available <= 0:
            logger.warning(
                f"当前监控数 ({current_count}) 已达上限 ({max_streams})，"
                f"无法恢复 {len(requests)} 个监控"
            )
            return 0
        
        if len(requests) > available:
            logger.warning(
                f"待恢复监控数 ({len(requests)}) 超过剩余容量 ({available})，"
                f"仅恢复前 {available} 个"
            )
            # 超出部分从持久化中移除
            for req in requests[available:]:
                self._persistence_manager.remove(req.session_id)
            requests = requests[:available]

        logger.info(
            f"正在恢复 {len(requests)} 个监控 "
            f"(当前 {current_count}/{max_streams})..."
        )

        success_count = 0
        for request in requests:
            try:
                # 不调用 start_monitor 以避免重复持久化
                result = self._start_monitor_internal(request, persist=False)
                if result.code == 0:
                    success_count += 1
                    logger.info(f"[{request.session_id}] 监控恢复成功")
                else:
                    logger.warning(f"[{request.session_id}] 监控恢复失败: {result.message}")
                    # 恢复失败，从持久化中移除
                    self._persistence_manager.remove(request.session_id)
            except Exception as e:
                logger.error(f"[{request.session_id}] 监控恢复异常: {e}")
                self._persistence_manager.remove(request.session_id)

        logger.info(f"监控恢复完成: 成功 {success_count}/{len(requests)}")
        return success_count

    def stop(self) -> None:
        """停止服务"""
        logger.info("正在停止直播挂机检测服务...")
        
        # 第一时间删除心跳，让新 pod 能立即认领本 pod 的 session
        # （K8s 滚动更新时，新 pod 可能在本 pod 完全停止前就已启动）
        if self._persistence_manager:
            self._persistence_manager.stop_heartbeat()
        
        self._running = False
        
        # 复制任务列表并清空（避免死锁：先释放锁再停止流）
        with self._tasks_lock:
            tasks_to_stop = list(self._tasks.values())
            self._tasks.clear()
        
        # 清空状态管理器（回调不会再找到状态，避免重复清理）
        self._state_manager.clear()
        
        # 在锁外停止所有流读取器（可能触发回调，但不会死锁）
        for task in tasks_to_stop:
            try:
                task.stream_reader.stop()
            except Exception as e:
                logger.error(f"停止流读取器失败: {e}")
        
        # 等待检测线程结束
        if self._detection_thread and self._detection_thread.is_alive():
            self._detection_thread.join(timeout=5)
        
        # 关闭线程池
        if self._detection_executor:
            self._detection_executor.shutdown(wait=False)

        # 关闭回调管理器
        self._callback_manager.close()
        
        # 关闭模型池（如果使用）
        if self._vad_pool:
            self._vad_pool.shutdown()
        if self._yamnet_pool:
            self._yamnet_pool.shutdown()
        
        logger.info("直播挂机检测服务已停止")
    
    def start_monitor(self, request: MonitorRequest) -> ApiResponse:
        """
        启动监控（API 调用入口）
        
        Args:
            request: 监控请求
            
        Returns:
            ApiResponse
        """
        result = self._start_monitor_internal(request, persist=True)
        return result
    
    def _start_monitor_internal(self, request: MonitorRequest, persist: bool = True) -> ApiResponse:
        """
        启动监控的内部实现
        
        Args:
            request: 监控请求
            persist: 是否持久化到 Redis（恢复监控时设为 False）
            
        Returns:
            ApiResponse
        """
        # 参数校验
        if not request.session_id:
            return ApiResponse(
                code=1002,
                message="invalid parameters: session_id is required"
            )
        if not request.stream_url:
            return ApiResponse(
                code=1002,
                message="invalid parameters: stream_url is required"
            )
        # 检查是否已在监控中
        # persist=True（新 API 请求）：检查 Redis，防止跨 pod 重复监控
        #   使用 is_actively_monitored() 而非 exists()，
        #   如果 owner pod 心跳已过期（孤儿 session），不拦截新请求
        # persist=False（恢复操作）：只检查内存，避免被 Redis 中自己的数据拦住
        if persist and self._persistence_manager and self._persistence_manager.is_actively_monitored(request.session_id):
            data = {"session_id": request.session_id}
            return ApiResponse(
                code=1001,
                message="room already being monitored",
                data=data
            )
        if self._state_manager.exists(request.session_id):
            state = self._state_manager.get(request.session_id)
            data = {"session_id": request.session_id}
            if state:
                data["status"] = state.status.value
                data["start_time"] = state.start_time.isoformat()
            return ApiResponse(
                code=1001,
                message="room already being monitored",
                data=data
            )
        
        # 检查服务容量
        if self._state_manager.is_full:
            stats = self._state_manager.get_stats()
            return ApiResponse(
                code=1003,
                message=f"service capacity reached, max {self.config.MAX_STREAMS} streams",
                data={
                    "current_count": stats["current_total"],
                    "max_count": self.config.MAX_STREAMS
                }
            )
        
        try:
            # 创建监控状态
            state = self._state_manager.add(request)
            
            # 创建监控任务
            ring_buffer = RingBuffer()
            
            stream_reader = StreamReader(
                session_id=request.session_id,
                stream_url=request.stream_url,
                ring_buffer=ring_buffer,
                on_status_change=lambda s: self._on_stream_status_change(request.session_id, s),
                on_error=lambda e: self._on_stream_error(request.session_id, e)
            )
            
            task = MonitorTask(
                state=state,
                ring_buffer=ring_buffer,
                stream_reader=stream_reader
            )
            
            with self._tasks_lock:
                self._tasks[request.session_id] = task
            
            # 启动流读取
            stream_reader.start()
            
            # 持久化到 Redis
            if persist and self._persistence_manager:
                self._persistence_manager.save(request)
            
            logger.info(f"启动监控成功: session_id={request.session_id}")
            
            return ApiResponse(
                code=0,
                message="success",
                data={
                    "session_id": request.session_id,
                    "status": "monitoring",
                    "start_time": state.start_time.isoformat()
                }
            )
            
        except Exception as e:
            logger.error(f"启动监控失败: session_id={request.session_id}, error={e}")
            return ApiResponse(
                code=5000,
                message=f"internal error: {str(e)}"
            )
    
    def _remove_monitor(self, session_id: str, stop_stream: bool = True) -> Optional[MonitorState]:
        """
        移除监控任务和状态的核心方法
        
        Args:
            session_id: 房间 ID
            stop_stream: 是否停止流读取器（流已断开时设为 False）
            
        Returns:
            被移除的 MonitorState，如果不存在返回 None
        """
        state = None
        task = None
        
        # 从 StateManager 中移除（先移除状态，这样回调不会再找到）
        if self._state_manager.exists(session_id):
            try:
                state = self._state_manager.remove(session_id)
            except Exception:
                pass
        
        # 从 _tasks 中移除（只获取 task，不在锁内停止流）
        with self._tasks_lock:
            task = self._tasks.pop(session_id, None)
        
        # 在锁外停止流读取器（避免死锁）
        if task and stop_stream:
            try:
                task.stream_reader.stop()
            except Exception as e:
                logger.error(f"[{session_id}] 停止流读取器失败: {e}")
        
        # 从 Redis 持久化中移除
        if self._persistence_manager:
            self._persistence_manager.remove(session_id)
        
        return state
    
    def stop_monitor(self, session_id: str) -> ApiResponse:
        """
        停止监控（API 调用）
        
        支持跨 pod 停止：如果 session 不在当前 pod，
        通过 Redis 发布停止信号，由持有该 session 的 pod 在检测循环中执行停止。
        
        Args:
            session_id: 房间 ID
            
        Returns:
            ApiResponse
        """
        # 情况 1: session 在当前 pod，直接停止
        if self._state_manager.exists(session_id):
            try:
                state = self._remove_monitor(session_id, stop_stream=True)
                
                if state is None:
                    return ApiResponse(
                        code=2001,
                        message="room not being monitored",
                        data={"session_id": session_id}
                    )
                
                duration = (datetime.now() - state.start_time).total_seconds()
                logger.info(f"停止监控成功: session_id={session_id}, duration={duration:.0f}秒")
                
                return ApiResponse(
                    code=0,
                    message="success",
                    data={
                        "session_id": session_id,
                        "status": "stopped",
                        "stop_time": datetime.now().isoformat(),
                        "duration_seconds": int(duration)
                    }
                )
                
            except Exception as e:
                logger.error(f"停止监控失败: session_id={session_id}, error={e}")
                return ApiResponse(
                    code=5000,
                    message=f"internal error: {str(e)}"
                )
        
        # 情况 2: session 不在当前 pod，检查 Redis 是否在其他 pod
        if self._persistence_manager and self._persistence_manager.exists(session_id):
            # 发布跨 pod 停止信号
            self._persistence_manager.publish_stop_signal(session_id)
            # 同时从 Redis 持久化中移除，防止重启后被恢复
            self._persistence_manager.remove(session_id)
            logger.info(f"[{session_id}] session 在其他 pod，已发布跨 pod 停止信号")
            return ApiResponse(
                code=0,
                message="success (signal sent to remote pod)",
                data={
                    "session_id": session_id,
                    "status": "stop_signal_sent",
                    "stop_time": datetime.now().isoformat(),
                }
            )

        # 情况 3: Redis 中也不存在
        return ApiResponse(
            code=2001,
            message="room not being monitored",
            data={"session_id": session_id}
        )
    
    def _stop_monitor_internal(self, session_id: str, reason: str = "idle") -> None:
        """
        内部停止监控（检测到挂机或流异常后调用）
        
        Args:
            session_id: 房间 ID
            reason: 停止原因 (idle / error / ended)
        """
        try:
            state = self._remove_monitor(session_id, stop_stream=True)
            
            if state:
                duration = (datetime.now() - state.start_time).total_seconds()
                logger.info(f"[{session_id}] 监控已停止: reason={reason}, duration={duration:.0f}秒")
                
        except Exception as e:
            logger.error(f"[{session_id}] 内部停止监控失败: {e}")
    
    def get_status(self, session_id: str) -> ApiResponse:
        """
        获取监控状态
        
        Args:
            session_id: 房间 ID
            
        Returns:
            ApiResponse
        """
        state = self._state_manager.get(session_id)
        
        if state is None:
            return ApiResponse(
                code=2001,
                message="room not found",
                data=None
            )
        
        return ApiResponse(
            code=0,
            message="success",
            data={
                "session_id": state.session_id,
                "stream_url": state.stream_url,
                "status": state.status.value,
                "is_idle": state.is_idle,
                "stream_status": state.stream_status.value,
                "start_time": state.start_time.isoformat(),
                "last_speech_time": state.last_speech_time.isoformat() if state.last_speech_time else None,
                "idle_duration_seconds": int(state.idle_duration_seconds),
                "anchor_id": state.anchor_id,
                "anchor_name": state.anchor_name
            }
        )
    
    def list_monitors(
        self,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None
    ) -> ApiResponse:
        """
        查询监控列表
        
        Args:
            page: 页码
            page_size: 每页数量
            status: 过滤状态
            
        Returns:
            ApiResponse
        """
        items, total = self._state_manager.list_paginated(page, page_size, status)
        
        return ApiResponse(
            code=0,
            message="success",
            data={
                "total": total,
                "page": page,
                "page_size": page_size,
                "list": [
                    {
                        "session_id": s.session_id,
                        "anchor_name": s.anchor_name,
                        "status": s.status.value,
                        "is_idle": s.is_idle,
                        "start_time": s.start_time.isoformat()
                    }
                    for s in items
                ]
            }
        )
    
    def _process_stop_signals(self) -> None:
        """
        检查并执行来自其他 pod 的停止信号
        
        从 Redis 消费与本 pod 监控的 session 相关的停止信号，
        对匹配的 session 执行停止操作。
        """
        if not self._persistence_manager or not self._persistence_manager.enabled:
            return
        
        try:
            with self._tasks_lock:
                local_ids = set(self._tasks.keys())
            
            if not local_ids:
                return
            
            to_stop = self._persistence_manager.consume_stop_signals(local_ids)
            for session_id in to_stop:
                logger.info(f"[{session_id}] 收到跨 pod 停止信号，执行停止")
                self._stop_monitor_internal(session_id, reason="remote_stop")
        except Exception as e:
            logger.error(f"处理跨 pod 停止信号异常: {e}")

    def _detection_loop(self) -> None:
        """
        定时检测循环（分批次执行）
        
        将所有直播流分成多个批次，每个批次在不同时间点检测，
        避免集中检测导致的负载峰值。
        
        例如：检测间隔30秒，分2批，每批间隔15秒
        - 第0秒：检测批次0（session_id hash % 2 == 0）
        - 第15秒：检测批次1（session_id hash % 2 == 1）
        - 第30秒：检测批次0
        - ...
        """
        detection_interval = self.config.DETECTION_INTERVAL_SECONDS
        num_batches = self.config.NUM_BATCHES  # 分批数量（可通过配置调整）
        batch_interval = detection_interval / num_batches  # 每批间隔
        current_batch = 0  # 当前批次
        
        logger.info(f"检测循环启动: 间隔={detection_interval}s, 分批={num_batches}, 每批间隔={batch_interval}s")
        
        while self._running:
            try:
                # 在每轮检测前，检查并执行跨 pod 停止信号
                self._process_stop_signals()
                
                self._run_detection_cycle(current_batch, num_batches)
            except Exception as e:
                logger.error(f"检测循环异常: {e}")
            
            # 切换到下一批次
            current_batch = (current_batch + 1) % num_batches
            
            # 等待下一批次
            time.sleep(batch_interval)
    
    def _run_detection_cycle(self, batch_index: int, num_batches: int) -> None:
        """
        执行一轮检测（只检测当前批次的任务）
        
        Args:
            batch_index: 当前批次索引 (0, 1, ..., num_batches-1)
            num_batches: 总批次数
        """
        with self._tasks_lock:
            tasks = list(self._tasks.values())
        
        # 基于索引顺序分配批次，保证每批任务数量差异最多为1
        # 例如：10个任务分3批 → [0,3,6,9], [1,4,7], [2,5,8]
        batch_tasks = [
            task for i, task in enumerate(tasks)
            if i % num_batches == batch_index
        ]
        
        logger.info(f"检测批次 {batch_index}/{num_batches}，任务数: {len(batch_tasks)}/{len(tasks)}")
        
        for task in batch_tasks:
            if not self._running:
                break
            
            # 提交到线程池执行
            self._detection_executor.submit(self._detect_task, task)
    
    def _detect_task(self, task: MonitorTask) -> None:
        """
        执行单个任务的检测
        
        Args:
            task: 监控任务
        """
        try:
            state = task.state
            
            # 检查流状态
            if state.stream_status in [
                StreamStatus.RECONNECTING,
                StreamStatus.ENDED
            ]:
                logger.error(f"[{state.session_id}] 流状态异常，跳过检测: {state.stream_status.value}")
                return
            
            # 获取音频数据
            audio_data = task.ring_buffer.get_recent_with_timestamp(
                seconds=self.config.DETECTION_WINDOW_SECONDS
            )
            
            if audio_data is None:
                logger.debug(f"[{state.session_id}] 缓冲区数据不足，跳过检测")
                return
            
            audio, audio_end_time = audio_data
            
            # 线程池模式：使用 IdleDetector
            detection_result = self._idle_detector.detect(
                session_id=state.session_id,
                audio=audio,
                audio_end_time=audio_end_time
            )

            # 使用 IdleDetector 的状态更新方法
            became_idle = self._idle_detector.update_state(state, detection_result)
            
            # 记录检测时间
            task.last_detection_time = datetime.now()
            
            # 检测到挂机：发起回调，保持连接，重置挂机计时
            if became_idle:
                logger.info(f"[{state.session_id}] 检测到挂机！发起回调，重置挂机计时")
                self._state_manager.increment_idle_count()
                self._callback_manager.send_idle_alert(state)
                
                # 重置挂机状态，从当前时间重新开始计算
                now = datetime.now()
                state.is_idle = False
                state.idle_start_time = None
                state.last_speech_time = now
                state.status = MonitorStatus.MONITORING
                # 挂机后重置不挂机回调计时
                state.last_no_idle_callback_time = now
            
            # 每 10 分钟发送一次不挂机状态回调
            if not became_idle:
                now = datetime.now()
                # 首次初始化：以监控开始时间为基准
                if state.last_no_idle_callback_time is None:
                    state.last_no_idle_callback_time = state.start_time
                
                elapsed = (now - state.last_no_idle_callback_time).total_seconds()
                if elapsed >= self.config.IDLE_THRESHOLD_SECONDS:  # 10 分钟 = 600 秒
                    logger.info(f"[{state.session_id}] 不挂机状态回调（已持续 {int(elapsed)} 秒未挂机）")
                    self._callback_manager.send_no_idle_alert(state)
                    state.last_no_idle_callback_time = now
                        
        except Exception as e:
            logger.error(f"[{task.state.session_id}] 检测任务执行异常: {e}")

    def _on_stream_status_change(self, session_id: str, status: StreamStatus) -> None:
        """
        流状态变更回调
        
        Args:
            session_id: 房间 ID
            status: 新状态
        """
        self._state_manager.update_stream_status(session_id, status)
        
        state = self._state_manager.get(session_id)
        if state is None:
            return
        
        if status == StreamStatus.ENDED:
            self._callback_manager.send_stream_ended(state, reason="end")
            # 流正常结束，清理任务和状态
            self._cleanup_task(session_id)
            

    def _on_stream_error(self, session_id: str, error: Exception) -> None:
        """
        流错误回调
        
        Args:
            session_id: 房间 ID
            error: 错误
        """
        logger.error(f"[{session_id}] 流错误: {error}")
        
        state = self._state_manager.get(session_id)
        if state:
            self._callback_manager.send_stream_ended(state, reason="error")
        
        # 流异常断开，清理任务和状态
        self._cleanup_task(session_id)
    
    def _cleanup_task(self, session_id: str) -> None:
        """
        清理监控任务和状态
        
        当流断开或出错时调用，从 _tasks 和 StateManager 中移除
        注意：不需要停止流，因为流已经断开
        
        Args:
            session_id: 房间 ID
        """
        try:
            state = self._remove_monitor(session_id, stop_stream=False)
            if state:
                logger.info(f"[{session_id}] 清理监控任务和状态完成")
        except Exception as e:
            logger.error(f"[{session_id}] 清理任务失败: {e}")
    
    def get_stats(self) -> dict:
        """获取服务统计信息"""
        uptime = 0
        if self._start_time:
            uptime = (datetime.now() - self._start_time).total_seconds()
        
        return {
            "running": self._running,
            "uptime_seconds": uptime,
            "state_manager": self._state_manager.get_stats(),
            "callback_manager": self._callback_manager.get_stats(),
            "vad_pool": self._vad_pool.get_stats() if self._vad_pool else None,
            "yamnet_pool": self._yamnet_pool.get_stats() if self._yamnet_pool else None,
            "idle_detector": self._idle_detector.get_stats() if self._idle_detector else None,
        }


# 全局服务实例
_service: Optional[LiveAudioAuditService] = None


def get_service() -> LiveAudioAuditService:
    """获取全局服务实例"""
    global _service
    if _service is None:
        _service = LiveAudioAuditService()
    return _service


def start_service() -> LiveAudioAuditService:
    """启动全局服务"""
    global _service
    _service = LiveAudioAuditService()
    _service.start()
    return _service


def stop_service() -> None:
    """停止全局服务"""
    global _service
    if _service:
        _service.stop()
        _service = None
