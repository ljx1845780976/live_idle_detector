"""
回调管理器 - 发送告警回调到业务系统
"""
import logging
import time
from datetime import datetime
from typing import Any

import httpx

from ..config import get_live_idle_detector_config
from ..models import CallbackEvent, EventType, MonitorState
from ..models.exceptions import CallbackFailedError

logger = logging.getLogger(__name__)


class CallbackManager:
    """
    回调管理器
    
    发送告警回调到业务系统，支持重试机制
    回调 URL 从配置中获取
    """

    def __init__(self):
        """初始化回调管理器"""
        self.config = get_live_idle_detector_config()

        # HTTP 客户端
        self._client = httpx.Client(timeout=self.config.CALLBACK_REQUEST_TIMEOUT)

        # 统计信息
        self._total_callbacks = 0
        self._success_callbacks = 0
        self._failed_callbacks = 0

    def close(self) -> None:
        """关闭回调管理器"""
        self._client.close()
        logger.info("回调管理器已关闭")

    def _send_callback(
            self,
            event: CallbackEvent,
            retry_count: int = 0
    ) -> bool:
        """
        发送回调（带重试）
        
        Args:
            event: 回调事件
            retry_count: 当前重试次数
            
        Returns:
            是否成功
        """
        callback_url = self.config.CALLBACK_URL
        if not callback_url:
            logger.warning(f"回调 URL 未配置，跳过回调: event={event.event_type.value}")
            return False

        self._total_callbacks += 1

        try:
            # 构造请求数据
            data = self._event_to_dict(event)

            # 发送请求
            response = self._client.post(
                callback_url,
                json=data,
                headers={"Content-Type": "application/json"}
            )

            if response.status_code == 200:
                self._success_callbacks += 1
                logger.info(
                    f"[{event.session_id}]回调成功: event={event.event_type.value} "
                )
                return True
            else:
                raise CallbackFailedError(
                    callback_url,
                    f"HTTP {response.status_code}: {response.text}"
                )

        except Exception as e:
            # 重试逻辑
            if retry_count < self.config.CALLBACK_MAX_RETRIES:
                retry_interval = self.config.CALLBACK_RETRY_INTERVAL

                logger.warning(
                    f"[{event.session_id}]回调失败，{retry_interval}秒后重试 "
                    f"({retry_count + 1}/{self.config.CALLBACK_MAX_RETRIES}): {e}"
                )

                time.sleep(retry_interval)
                return self._send_callback(event, retry_count + 1)

            # 重试次数超限
            self._failed_callbacks += 1
            logger.error(
                f"[{event.session_id}]回调失败，已达最大重试次数: event={event.event_type.value}, "
                f",error={e}"
            )
            return False

    @staticmethod
    def _event_to_dict(event: CallbackEvent) -> dict:
        """将事件转换为字典"""
        data: dict[str, Any] = {
            "event_type": event.event_type.value,
            "session_id": event.session_id,
        }

        # 可选字段
        if event.anchor_id:
            data["anchor_id"] = event.anchor_id
        if event.anchor_name:
            data["anchor_name"] = event.anchor_name
        if event.stream_url:
            data["stream_url"] = event.stream_url

        # 挂机相关
        if event.idle_start_time:
            data["idle_start_time"] = event.idle_start_time
        if event.idle_duration_seconds is not None:
            data["idle_duration_seconds"] = event.idle_duration_seconds

        # 流结束相关
        if event.reason:
            data["reason"] = event.reason
        if event.start_time:
            data["start_time"] = event.start_time
        if event.total_duration_seconds is not None:
            data["total_duration_seconds"] = event.total_duration_seconds

        return data

    def send_idle_alert(self, state: MonitorState) -> bool:
        """
        发送挂机告警
        
        Args:
            state: 监控状态
            
        Returns:
            是否成功
        """
        total_duration = (datetime.now() - state.start_time).total_seconds()

        event = CallbackEvent(
            event_type=EventType.ANCHOR_IDLE,
            session_id=state.session_id,
            anchor_id=state.anchor_id,
            anchor_name=state.anchor_name,
            stream_url=state.stream_url,
            idle_start_time=int(state.idle_start_time.timestamp()) if state.idle_start_time else None,
            idle_duration_seconds=int(state.idle_duration_seconds),
            reason="idle",
            start_time=int(datetime.now().timestamp()),
            total_duration_seconds=int(total_duration)
        )

        return self._send_callback(event)

    def send_no_idle_alert(self, state: MonitorState) -> bool:
        """
        发送不挂机状态回调（定时心跳）
        
        Args:
            state: 监控状态
            
        Returns:
            是否成功
        """
        total_duration = (datetime.now() - state.start_time).total_seconds()

        event = CallbackEvent(
            event_type=EventType.ANCHOR_NO_IDLE,
            session_id=state.session_id,
            anchor_id=state.anchor_id,
            anchor_name=state.anchor_name,
            stream_url=state.stream_url,
            reason="no_idle",
            start_time=int(state.start_time.timestamp()),
            total_duration_seconds=int(total_duration)
        )

        return self._send_callback(event)

    def send_stream_ended(
            self,
            state: MonitorState,
            reason: str = "end"
    ) -> bool:
        """
        发送直播结束通知
        
        Args:
            state: 监控状态
            reason: 结束原因 (normal / reconnect_failed / error / idle)
            
        Returns:
            是否成功
        """
        total_duration = (datetime.now() - state.start_time).total_seconds()

        event = CallbackEvent(
            event_type=EventType.STREAM_ENDED,
            session_id=state.session_id,
            anchor_id=state.anchor_id,
            anchor_name=state.anchor_name,
            stream_url=state.stream_url,
            reason=reason,
            start_time=int(state.start_time.timestamp()),
            total_duration_seconds=int(total_duration)
        )

        return self._send_callback(event)

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_callbacks": self._total_callbacks,
            "success_callbacks": self._success_callbacks,
            "failed_callbacks": self._failed_callbacks,
            "success_rate": (
                self._success_callbacks / self._total_callbacks
                if self._total_callbacks > 0 else 0
            ),
        }
