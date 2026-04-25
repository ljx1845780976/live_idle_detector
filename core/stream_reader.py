"""
直播流读取器 - 使用 FFmpeg 子进程只拉取音频流

优势：
- 只拉音频流，节省 80%+ 带宽
- FFmpeg 直接输出 16kHz/mono/s16le PCM
- 子进程隔离，更稳定
"""
import logging
import subprocess
import threading
import time
from datetime import datetime
from typing import Optional, Callable

import numpy as np

from ..models import StreamStatus
from .ring_buffer import RingBuffer, SAMPLE_RATE

logger = logging.getLogger(__name__)


class StreamConnectionError(Exception):
    """流连接错误"""
    pass


class StreamReader:
    """
    直播流读取器（FFmpeg 子进程版本）

    使用 FFmpeg 只拉取音频流，自动重采样为 16kHz/mono/s16le

    特性：
    - 只拉音频，节省带宽
    - 自动重采样
    - 自动断线重连
    - 线程安全

    使用方式：
        reader = StreamReader(session_id, stream_url, ring_buffer)
        reader.start()
        # ...
        reader.stop()
    """

    def __init__(
            self,
            session_id: str,
            stream_url: str,
            ring_buffer: Optional[RingBuffer] = None,
            on_status_change: Optional[Callable[[StreamStatus], None]] = None,
            on_error: Optional[Callable[[Exception], None]] = None
    ):
        """
        初始化流读取器

        Args:
            session_id: 直播间id
            stream_url: 直播流地址 (RTMP/HLS/FLV)
            ring_buffer: 环形缓冲区，为 None 时自动创建
            on_status_change: 状态变更回调
            on_error: 错误回调
        """
        self.session_id = session_id
        self.stream_url = stream_url

        # 配置

        # 环形缓冲区self.config.SAMPLE_RATE
        self.ring_buffer = ring_buffer

        # 回调函数
        self._on_status_change = on_status_change
        self._on_error = on_error

        # 状态
        self._status = StreamStatus.PENDING
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None

        # 重连配置
        self._retry_count = 0
        self._max_retries = 3
        self._retry_interval = 3  # 秒
        self._had_data_this_session = False  # 本次连接是否收到过数据

        # 心跳检测
        self._last_data_time: Optional[datetime] = None
        self._heartbeat_timeout = 30  # 秒

        # 统计信息
        self._start_time: Optional[datetime] = None

    @property
    def status(self) -> StreamStatus:
        """获取当前状态"""
        return self._status

    @property
    def last_data_time(self) -> Optional[datetime]:
        """最后收到数据的时间"""
        return self._last_data_time

    def _set_status(self, status: StreamStatus) -> None:
        """设置状态并触发回调"""
        old_status = self._status
        self._status = status

        if old_status != status:
            logger.info(f"[{self.session_id}] 流状态变更: {old_status.value} -> {status.value}")
            if self._on_status_change:
                try:
                    self._on_status_change(status)
                except Exception as e:
                    logger.error(f"[{self.session_id}] 状态变更回调执行失败: {e}")

    def _build_ffmpeg_cmd(self) -> list:
        """
        构建 FFmpeg 命令

        输出格式：16kHz, mono, s16le (小端16位有符号整数)
        支持 HLS、RTMP、HTTP-FLV 等多种协议
        """
        cmd = [
            'ffmpeg',
            '-hide_banner',
            '-loglevel', 'error',
            # 容错参数：忽略时间戳问题，丢弃损坏帧
            '-fflags', '+genpts+discardcorrupt+igndts',
        ]
        
        # 根据协议/格式添加特定参数
        url_lower = self.stream_url.lower()
        
        if url_lower.startswith('rtmp://'):
            # RTMP 特定参数
            cmd.extend([
                '-rtmp_live', 'live',
                '-rtmp_buffer', '1000',  # 1秒缓冲
            ])
        elif '.flv' in url_lower or 'flv' in url_lower:
            # HTTP-FLV 直播流参数
            cmd.extend([
                '-reconnect', '1',  # 断开后自动重连
                '-reconnect_streamed', '1',  # 流式传输时也重连
                '-reconnect_delay_max', '10',  # 最大重连延迟 10 秒
                '-reconnect_on_network_error', '1',  # 网络错误时重连
                '-reconnect_on_http_error', '4xx,5xx',  # HTTP 错误时重连
                '-rw_timeout', '30000000',  # 读写超时 30 秒
                '-analyzeduration', '5000000',  # 分析时长 5 秒
                '-probesize', '5000000',  # 探测大小 5MB
            ])
        elif '.m3u8' in url_lower or 'hls' in url_lower:
            # HLS 特定参数
            cmd.extend([
                '-reconnect', '1',
                '-reconnect_streamed', '1',
                '-reconnect_delay_max', '10',
                '-reconnect_on_network_error', '1',
                '-reconnect_on_http_error', '4xx,5xx',
                '-rw_timeout', '30000000',
                '-live_start_index', '-1',  # 从最新分片开始
            ])
        else:
            # 其他 HTTP 流
            cmd.extend([
                '-reconnect', '1',
                '-reconnect_streamed', '1',
                '-reconnect_delay_max', '10',
                '-rw_timeout', '30000000',
            ])
        
        # 输入流
        cmd.extend(['-i', self.stream_url])
        
        # 输出参数（通用）
        cmd.extend([
            # 只拉音频
            '-vn',
            # 音频重采样
            '-acodec', 'pcm_s16le',  # 16位有符号小端
            '-ar', str(SAMPLE_RATE),  # 16000 Hz
            '-ac', '1',  # 单声道
            # 输出到 stdout
            '-f', 's16le',  # 原始 PCM 格式
            'pipe:1'
        ])
        
        return cmd

    def start(self) -> None:
        """启动流读取（非阻塞）"""
        if self._running:
            logger.warning(f"[{self.session_id}] 流读取器已在运行")
            return

        self._running = True
        self._start_time = datetime.now()

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        logger.info(f"[{self.session_id}] 流读取器启动: {self.stream_url}")

    def stop(self) -> None:
        """停止流读取"""
        self._running = False

        # 终止 FFmpeg 进程
        if self._process:
            try:
                self._process.terminate()
                self._process.wait(timeout=3)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

        self._set_status(StreamStatus.ENDED)
        logger.info(f"[{self.session_id}] 流读取器停止: {self.stream_url}")

    def _run_loop(self) -> None:
        """主循环（带重连逻辑）"""
        while self._running:
            try:
                self._set_status(StreamStatus.CONNECTED)
                self._read_stream()

                # _read_stream 正常返回说明 FFmpeg 退出了
                # 但 _running 仍为 True，说明不是主动停止，应继续重连
                if not self._running:
                    break

                # 这种情况理论上不会发生（因为 _read_stream 中会抛出异常）
                # 但作为保险，也触发重连
                logger.warning(f"[{self.session_id}] 流意外结束，尝试重连")
                self._handle_disconnect(StreamConnectionError("Stream ended unexpectedly"))

            except StreamConnectionError as e:
                if not self._running:
                    break
                self._handle_disconnect(e)

            except Exception as e:
                logger.error(f"[{self.session_id}] 流读取异常: {e}")
                self._set_status(StreamStatus.ERROR)
                if self._on_error:
                    self._on_error(e)
                break
        
        # 循环结束，设置最终状态
        if self._status != StreamStatus.ERROR:
            self._set_status(StreamStatus.ENDED)
            logger.info(f"[{self.session_id}] 直播流结束: {self.stream_url}")

    def _read_stream(self) -> None:
        """使用 FFmpeg 子进程读取音频流"""
        cmd = self._build_ffmpeg_cmd()
        logger.info(f"[{self.session_id}] 启动 FFmpeg")

        try:
            # 使用 DEVNULL 丢弃 stderr，避免缓冲区满阻塞
            # 错误信息通过 return code 判断
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError:
            raise StreamConnectionError("FFmpeg not found. Please install FFmpeg.")
        except Exception as e:
            raise StreamConnectionError(f"Failed to start FFmpeg: {e}")

        # 启动 stderr 读取线程（防止缓冲区满阻塞）
        stderr_output = []

        def read_stderr():
            try:
                for line in self._process.stderr:
                    stderr_output.append(line.decode('utf-8', errors='ignore'))
            except Exception:
                pass

        stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        stderr_thread.start()

        # 等待一小段时间，检查进程是否立即退出
        time.sleep(0.5)
        if self._process.poll() is not None:
            # 进程已退出，读取错误信息
            stderr_thread.join(timeout=1)
            stderr_msg = ''.join(stderr_output)
            return_code = self._process.poll()
            logger.error(f"[{self.session_id}] FFmpeg 立即退出 (code={return_code}): {stderr_msg[:500]}")
            raise StreamConnectionError(f"FFmpeg exited immediately with code {return_code}: {stderr_msg[:200]}")

        # 音频参数
        bytes_per_sample = 2  # s16le = 2 bytes
        bytes_per_second = SAMPLE_RATE * bytes_per_sample  # 32000 bytes/秒

        # 累积缓冲区
        buffer = b''

        logger.info(f"[{self.session_id}] FFmpeg 连接成功，开始读取音频流")
        
        # 重置本次连接的数据标记
        self._had_data_this_session = False
        
        # 清空环形缓冲区（重连后旧数据的时间戳已过期）
        if self.ring_buffer:
            self.ring_buffer.clear()
            logger.info(f"[{self.session_id}] 环形缓冲区已清空")

        try:
            while self._running and self._process.poll() is None:
                # 读取数据块（约 100ms 的数据）
                chunk_size = bytes_per_second // 10  # 3200 bytes
                data = self._process.stdout.read(chunk_size)

                if not data:
                    # EOF 或连接断开
                    logger.warning(f"[{self.session_id}] FFmpeg stdout 无数据")
                    break

                # 标记已收到数据
                if not self._had_data_this_session:
                    self._had_data_this_session = True
                    
                buffer += data
                self._last_data_time = datetime.now()

                # 凑满 1 秒数据
                while len(buffer) >= bytes_per_second:
                    # 取 1 秒数据
                    one_second_bytes = buffer[:bytes_per_second]
                    buffer = buffer[bytes_per_second:]

                    # 转换为 numpy 数组
                    audio_int16 = np.frombuffer(one_second_bytes, dtype=np.int16)
                    audio_float = audio_int16.astype(np.float32) / 32768.0

                    # 写入环形缓冲区
                    self.ring_buffer.append(audio_float)

        finally:
            # 检查 FFmpeg 是否报错
            if self._process:
                return_code = self._process.poll()
                
                # 等待 stderr 线程结束
                stderr_thread.join(timeout=1)
                stderr_msg = ''.join(stderr_output)

                if return_code is not None and return_code != 0:
                    if stderr_msg:
                        logger.error(f"[{self.session_id}] FFmpeg 错误 (code={return_code}): {stderr_msg[:500]}")

                    if self._running:
                        raise StreamConnectionError(f"FFmpeg exited with code {return_code}")
                
                elif return_code == 0:
                    # FFmpeg 正常退出（可能是直播结束或 CDN 断开连接）
                    if self._had_data_this_session:
                        # 曾收到数据，说明是 CDN 临时断开，重置重连计数
                        self._retry_count = 0
                        logger.warning(f"[{self.session_id}] FFmpeg 正常退出 (code=0, 曾收到数据), 重置重连计数")
                    else:
                        # 从未收到数据，可能直播已结束，不重置计数
                        logger.warning(f"[{self.session_id}] FFmpeg 正常退出 (code=0, 未收到数据), stderr: {stderr_msg[:200] if stderr_msg else '无'}")
                    
                    if self._running:
                        raise StreamConnectionError("FFmpeg exited normally (stream may still be live)")

                # 清理进程
                try:
                    self._process.terminate()
                    self._process.wait(timeout=1)
                except Exception:
                    pass
                self._process = None

    def _handle_disconnect(self, error: Exception) -> None:
        """处理断开连接"""
        self._set_status(StreamStatus.RECONNECTING)
        self._retry_count += 1

        if self._retry_count > self._max_retries:
            # 重连次数超限
            logger.error(f"[{self.session_id}] 重连次数超限 ({self._max_retries})，停止重连")
            self._set_status(StreamStatus.ENDED)
            self._running = False
            return

        # 等待后重连（使用指数退避）
        wait_time = self._retry_interval * (2 ** (self._retry_count - 1))
        wait_time = min(wait_time, 10)  # 最大 10 秒

        logger.warning(
            f"[{self.session_id}] 流断开: {error}, {wait_time}秒后重连 "
            f"({self._retry_count}/{self._max_retries})"
        )
        time.sleep(wait_time)

    def check_heartbeat(self) -> bool:
        """
        心跳检测

        检测是否长时间无数据（流还在但没数据的情况）

        Returns:
            True 表示正常，False 表示超时
        """
        if self._last_data_time is None:
            return True

        idle_seconds = (datetime.now() - self._last_data_time).total_seconds()

        if idle_seconds > self._heartbeat_timeout:
            logger.warning(f"[{self.session_id}] 心跳超时: {idle_seconds:.0f}秒无数据")
            return False

        return True

    def get_stats(self) -> dict:
        """获取统计信息"""
        duration = 0
        if self._start_time:
            duration = (datetime.now() - self._start_time).total_seconds()

        return {
            "session_id": self.session_id,
            "stream_url": self.stream_url,
            "status": self._status.value,
            "start_time": self._start_time.isoformat() if self._start_time else None,
            "duration_seconds": duration,
            "last_data_time": self._last_data_time.isoformat() if self._last_data_time else None,
            "retry_count": self._retry_count,
            "buffer_stats": self.ring_buffer.get_stats() if self.ring_buffer else None,
        }
