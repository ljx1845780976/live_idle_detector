"""
监控状态持久化管理器

使用 Redis 存储当前监控的直播流信息，支持多 pod 部署。
通过心跳机制解决 pod 重启后 HOSTNAME 变化导致无法恢复 session 的问题：
  - 每个 pod 定期刷新心跳 key（带 TTL）
  - 恢复时，如果 session 的 owner pod 心跳已过期，说明该 pod 已死亡，当前 pod 可以认领
  - 运行中的 pod 之间不会互相抢 session
"""
import json
import logging
import os
import threading
from typing import List, Optional, Set, TYPE_CHECKING

from ..models import MonitorRequest

if TYPE_CHECKING:
    from app.infra.database.redis_client import RedisClient

logger = logging.getLogger(__name__)


class PersistenceManager:
    """
    监控状态持久化管理器（支持多 pod，心跳 + 孤儿认领）
    
    Redis 数据结构：
        HSET live_idle_detector:monitors <session_id> {"node_id": "xxx", ...}
        SETEX live_idle_detector:heartbeat:<node_id> <ttl> "1"
    """

    REDIS_KEY = "live_idle_detector:monitors"
    HEARTBEAT_PREFIX = "live_idle_detector:heartbeat:"
    STOP_SIGNALS_KEY = "live_idle_detector:stop_signals"
    HEARTBEAT_TTL = 40          # 心跳过期时间（秒）
    HEARTBEAT_INTERVAL = 20     # 心跳刷新间隔（秒），应 < TTL 的 1/2

    def __init__(self, redis_client: Optional["RedisClient"] = None, detection_interval: int = 30):
        """
        初始化持久化管理器

        Args:
            redis_client: RedisClient 实例（来自 app.infra.database.redis_client）
            detection_interval: 检测间隔（秒），用于计算停止信号过期时间
        """
        self._redis_client = redis_client
        self._enabled = redis_client is not None
        self._stop_signal_ttl = detection_interval * 2  # 停止信号过期时间 = 检测间隔的 2 倍
        self._node_id = os.getenv("HOSTNAME", "unknown")

        # 心跳线程
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._heartbeat_running = False

        # 上次 get_all() 中因 owner 心跳存活而被跳过的 session 数量
        self._last_skipped_alive_count = 0

        if self._enabled:
            logger.info(f"持久化管理器已启用（Redis），node_id={self._node_id}")
        else:
            logger.warning("持久化管理器未启用（Redis 未配置）")

    @property
    def enabled(self) -> bool:
        """是否启用"""
        return self._enabled

    @property
    def node_id(self) -> str:
        """当前 pod 标识"""
        return self._node_id

    @property
    def _client(self):
        """获取底层 Redis 客户端"""
        return self._redis_client.client if self._redis_client else None

    # ==================== 心跳管理 ====================

    def start_heartbeat(self) -> None:
        """启动心跳线程，定期刷新当前 pod 的心跳 key"""
        if not self._enabled or self._heartbeat_running:
            return

        self._heartbeat_running = True
        # 先立即写一次心跳
        self._refresh_heartbeat()

        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
        )
        self._heartbeat_thread.start()
        logger.info(f"心跳线程已启动: node_id={self._node_id}, interval={self.HEARTBEAT_INTERVAL}s, ttl={self.HEARTBEAT_TTL}s")

    def stop_heartbeat(self) -> None:
        """停止心跳线程并删除心跳 key"""
        self._heartbeat_running = False
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=5)

        # 删除心跳 key，让其他 pod 可以立即认领本 pod 的 session
        if self._enabled and self._client:
            try:
                self._client.delete(self._heartbeat_key)
                logger.info(f"已删除心跳 key: {self._heartbeat_key}")
            except Exception as e:
                logger.error(f"删除心跳 key 失败: {e}")

    @property
    def _heartbeat_key(self) -> str:
        return f"{self.HEARTBEAT_PREFIX}{self._node_id}"

    def _heartbeat_loop(self) -> None:
        """心跳刷新循环"""
        import time
        while self._heartbeat_running:
            try:
                self._refresh_heartbeat()
            except Exception as e:
                logger.error(f"心跳刷新失败: {e}")
            time.sleep(self.HEARTBEAT_INTERVAL)

    def _refresh_heartbeat(self) -> None:
        """刷新当前 pod 的心跳"""
        if not self._client:
            return
        self._client.setex(self._heartbeat_key, self.HEARTBEAT_TTL, "1")

    def _is_node_alive(self, node_id: str) -> bool:
        """检查指定 node 的心跳是否仍然存活"""
        if not self._client:
            return False
        try:
            return self._client.exists(f"{self.HEARTBEAT_PREFIX}{node_id}") > 0
        except Exception:
            return False

    # ==================== CRUD ====================

    def save(self, request: MonitorRequest) -> bool:
        """
        保存监控请求到 Redis（附带当前 node_id）
        
        Args:
            request: 监控请求
            
        Returns:
            是否成功
        """
        if not self._enabled or not self._client:
            return False

        try:
            data = {
                "session_id": request.session_id,
                "stream_url": request.stream_url,
                "node_id": self._node_id,
            }
            self._client.hset(self.REDIS_KEY, request.session_id, json.dumps(data))
            logger.info(f"[{request.session_id}] 监控状态已持久化 (node={self._node_id})")
            return True
        except Exception as e:
            logger.error(f"[{request.session_id}] 保存监控状态失败: {e}")
            return False
    
    def remove(self, session_id: str) -> bool:
        """
        从 Redis 移除监控请求
        
        Args:
            session_id: 房间 ID
            
        Returns:
            是否成功
        """
        if not self._enabled or not self._client:
            return False
        
        try:
            self._client.hdel(self.REDIS_KEY, session_id)
            logger.info(f"[{session_id}] 监控状态已从持久化中移除")
            return True
        except Exception as e:
            logger.error(f"[{session_id}] 移除监控状态失败: {e}")
            return False
    
    @property
    def last_skipped_alive_count(self) -> int:
        """上次 get_all() 中因 owner 心跳存活而被跳过的 session 数量"""
        return self._last_skipped_alive_count

    def get_all(self) -> List[MonitorRequest]:
        """
        获取当前 pod 应该恢复的所有监控请求

        恢复逻辑（心跳 + 孤儿认领）：
          1. session 的 node_id == 当前 pod → 直接恢复（正常场景几乎不会发生，除非 HOSTNAME 未变）
          2. session 的 owner pod 心跳已过期 → 孤儿 session，认领并恢复
          3. session 的 owner pod 心跳仍存活 → 跳过，该 pod 正在处理
        
        Returns:
            监控请求列表
        """
        if not self._enabled or not self._client:
            self._last_skipped_alive_count = 0
            return []
        
        requests = []
        skipped_alive = 0
        try:
            data = self._client.hgetall(self.REDIS_KEY)
            
            for session_id, value in data.items():
                try:
                    if isinstance(session_id, bytes):
                        session_id = session_id.decode('utf-8')
                    if isinstance(value, bytes):
                        value = value.decode('utf-8')
                    
                    item = json.loads(value)
                    stored_node_id = item.pop("node_id", None)

                    # 情况 1: 属于当前 pod（HOSTNAME 未变的场景，如 StatefulSet）
                    if stored_node_id == self._node_id:
                        requests.append(MonitorRequest(**item))
                        continue

                    # 情况 2: owner pod 心跳仍存活 → 跳过
                    if self._is_node_alive(stored_node_id):
                        skipped_alive += 1
                        logger.info(
                            f"跳过活跃 pod 的 session: session_id={session_id}, "
                            f"owner={stored_node_id} (心跳存活)"
                        )
                        continue

                    # 情况 3: owner pod 心跳已过期 → 孤儿 session，认领
                    logger.info(
                        f"认领孤儿 session: session_id={session_id}, "
                        f"原 owner={stored_node_id} (心跳已过期), 新 owner={self._node_id}"
                    )
                    # 更新 Redis 中的 node_id 为当前 pod（不修改 item 本身）
                    self._client.hset(
                        self.REDIS_KEY,
                        session_id,
                        json.dumps({**item, "node_id": self._node_id}),
                    )
                    requests.append(MonitorRequest(**item))

                except Exception as e:
                    logger.error(f"解析监控数据失败: session_id={session_id}, error={e}")
            
            self._last_skipped_alive_count = skipped_alive
            logger.info(
                f"从 Redis 获取到 {len(requests)} 个待恢复监控, "
                f"跳过 {skipped_alive} 个活跃 pod 的 session "
                f"(node={self._node_id})"
            )
            return requests
            
        except Exception as e:
            logger.error(f"获取所有监控状态失败: {e}")
            self._last_skipped_alive_count = 0
            return []

    def exists(self, session_id: str) -> bool:
        """
        检查 session_id 是否存在于 Redis 中（全局检查，不区分 pod）

        Args:
            session_id: 会话 ID

        Returns:
            存在返回 True，不存在或出错返回 False
        """
        if not self._enabled or not self._client:
            return False

        try:
            return self._client.hexists(self.REDIS_KEY, session_id)
        except Exception as e:
            logger.error(f"[{session_id}] 检查监控状态是否存在失败: {e}")
            return False

    def is_actively_monitored(self, session_id: str) -> bool:
        """
        检查 session_id 是否正在被某个存活的 pod 监控
        
        与 exists() 的区别：exists() 只检查 Redis 中是否有记录，
        而本方法还会检查 owner pod 的心跳是否存活。
        如果 owner pod 已死亡（心跳过期），返回 False（孤儿 session 不算"正在监控"）。
        
        Args:
            session_id: 会话 ID
            
        Returns:
            True: session 存在且 owner pod 心跳存活（正在被监控）
            False: session 不存在 / owner pod 已死亡 / 出错
        """
        if not self._enabled or not self._client:
            return False

        try:
            value = self._client.hget(self.REDIS_KEY, session_id)
            if not value:
                return False
            
            if isinstance(value, bytes):
                value = value.decode('utf-8')
            
            item = json.loads(value)
            stored_node_id = item.get("node_id")
            
            if not stored_node_id:
                return False
            
            # 如果是自己的 session，当然算"正在监控"
            if stored_node_id == self._node_id:
                return True
            
            # 检查 owner pod 的心跳
            alive = self._is_node_alive(stored_node_id)
            if not alive:
                logger.info(
                    f"[{session_id}] owner pod {stored_node_id} 心跳已过期，"
                    f"该 session 为孤儿状态，不拦截新请求"
                )
            return alive
            
        except Exception as e:
            logger.error(f"[{session_id}] 检查活跃监控状态失败: {e}")
            return False
    
    # ==================== 跨 pod 停止信号 ====================

    def publish_stop_signal(self, session_id: str) -> bool:
        """
        发布停止信号（用于跨 pod 停止监控）
        
        当 stop API 请求落在不持有该 session 的 pod 上时，
        通过 Redis SET 发布信号，持有该 session 的 pod 会在检测循环中消费。
        
        Args:
            session_id: 要停止的会话 ID
            
        Returns:
            是否成功
        """
        if not self._enabled or not self._client:
            return False
        try:
            self._client.sadd(self.STOP_SIGNALS_KEY, session_id)
            self._client.expire(self.STOP_SIGNALS_KEY, self._stop_signal_ttl)
            logger.info(f"[{session_id}] 已发布跨 pod 停止信号 (TTL={self._stop_signal_ttl}s)")
            return True
        except Exception as e:
            logger.error(f"[{session_id}] 发布停止信号失败: {e}")
            return False

    def consume_stop_signals(self, local_session_ids: Set[str]) -> List[str]:
        """
        消费与本 pod 相关的停止信号
        
        从 Redis SET 中获取所有待停止的 session_id，
        筛选出本 pod 正在监控的，消费后从 SET 中移除。
        
        Args:
            local_session_ids: 当前 pod 正在监控的所有 session_id 集合
            
        Returns:
            需要停止的 session_id 列表
        """
        if not self._enabled or not self._client or not local_session_ids:
            return []
        try:
            # 一次获取所有待停止信号
            pending = self._client.smembers(self.STOP_SIGNALS_KEY)
            if not pending:
                return []
            
            # 解码
            pending_ids = set()
            for item in pending:
                if isinstance(item, bytes):
                    pending_ids.add(item.decode('utf-8'))
                else:
                    pending_ids.add(item)
            
            # 取交集：本 pod 持有的 session 中哪些需要停止
            to_stop = list(pending_ids & local_session_ids)
            
            # 清理过期信号：session 已不在 monitors 中（已被停止），但信号还残留在 SET 里
            # 例如：session 因挂机检测/流断开自行停止，但停止信号还没被消费
            stale = set()
            leftover = pending_ids - local_session_ids  # 不属于本 pod 的信号
            for sid in leftover:
                if not self._client.hexists(self.REDIS_KEY, sid):
                    stale.add(sid)

            to_remove = set(to_stop) | stale
            if to_remove:
                self._client.srem(self.STOP_SIGNALS_KEY, *to_remove)
            
            if to_stop:
                logger.info(f"消费到 {len(to_stop)} 个跨 pod 停止信号: {to_stop}")
            if stale:
                logger.info(f"清理 {len(stale)} 个过期停止信号: {list(stale)}")
            
            return to_stop
        except Exception as e:
            logger.error(f"消费停止信号失败: {e}")
            return []

    def clear(self) -> bool:
        """
        清空所有监控状态（服务正常停止时可选调用）
        
        Returns:
            是否成功
        """
        if not self._enabled or not self._client:
            return False
        
        try:
            self._client.delete(self.REDIS_KEY)
            logger.info("已清空所有持久化的监控状态")
            return True
        except Exception as e:
            logger.error(f"清空监控状态失败: {e}")
            return False
    
