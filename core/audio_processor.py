"""
音频处理模块 - 静音检测和音频预处理
"""
import numpy as np

from ..config import get_live_idle_detector_config

# 采样率（与 ring_buffer 保持一致）
SAMPLE_RATE = 16000


class AudioProcessor:
    """
    音频处理器
    
    功能：
    - 静音检测（分帧 RMS 能量计算，避免短时有声被整段平均稀释）
    - 音频预处理
    """
    
    def __init__(self):
        """
        初始化音频处理器
        """
        self.config = get_live_idle_detector_config()
        
        # 将 dB 阈值转换为线性幅度
        self.silence_threshold_linear = self._db_to_linear(self.config.SILENCE_THRESHOLD_DB)
        
        # 子帧大小：1 秒对应的采样数
        self._frame_samples = SAMPLE_RATE * self.config.CHUNK_SECONDS
    
    @staticmethod
    def _db_to_linear(db: float) -> float:
        """
        将 dB 转换为线性幅度
        
        Args:
            db: 分贝值
            
        Returns:
            线性幅度值
        """
        return 10 ** (db / 20)
    
    @staticmethod
    def _linear_to_db(linear: float) -> float:
        """
        将线性幅度转换为 dB

        Args:
            linear: 线性幅度值

        Returns:
            分贝值
        """
        if linear <= 0:
            return -float('inf')
        return 20 * np.log10(linear)

    def _calculate_rms(self, audio: np.ndarray) -> float:
        """
        计算音频的 RMS（均方根）能量
        
        Args:
            audio: 音频数据 (numpy array, 范围 [-1, 1])
            
        Returns:
            RMS 能量值
        """
        if len(audio) == 0:
            return 0.0
        
        return float(np.sqrt(np.mean(audio ** 2)))
    
    def detect_silence(self, audio: np.ndarray) -> tuple[bool, float, float]:
        """
        分帧静音检测（返回详细信息）
        
        将音频按 1 秒（chunk_seconds）切分为子帧，逐帧计算 RMS：
        - 只要任意一个子帧的 RMS 超过静音阈值，即判定整段为「非静音」
        - 返回所有子帧中的最大 RMS 值（代表最响亮的那一帧）
        
        这样即使 30 秒中只有 1 秒说话，也不会因为整段平均而被判为静音。
        
        Args:
            audio: 音频数据 (numpy array, 范围 [-1, 1])
            
        Returns:
            (是否静音, 最大子帧RMS线性值, 最大子帧RMS分贝值)
        """
        if len(audio) == 0:
            return True, 0.0, -float('inf')
        
        frame_size = self._frame_samples
        
        # 如果音频太短（不足一帧），直接整段计算
        if len(audio) <= frame_size:
            rms = self._calculate_rms(audio)
            rms_db = self._linear_to_db(rms)
            return rms < self.silence_threshold_linear, rms, rms_db
        
        # 分帧计算 RMS，找出最大值
        max_rms = 0.0
        num_frames = len(audio) // frame_size
        
        for i in range(num_frames):
            frame = audio[i * frame_size : (i + 1) * frame_size]
            rms = self._calculate_rms(frame)

            if rms > max_rms:
                max_rms = rms
            # 提前退出：已发现非静音帧，不需要再比较更大值
            if max_rms >= self.silence_threshold_linear:
                break
        
        # 处理尾部不足一帧的部分
        remainder = len(audio) % frame_size
        if remainder > 0 and max_rms < self.silence_threshold_linear:
            tail_rms = self._calculate_rms(audio[-remainder:])
            if tail_rms > max_rms:
                max_rms = tail_rms
        
        max_rms_db = self._linear_to_db(max_rms)
        is_silent = max_rms < self.silence_threshold_linear
        
        return is_silent, max_rms, max_rms_db
    
    @staticmethod
    def convert_to_float32(audio: np.ndarray) -> np.ndarray:
        """
        将音频转换为 float32 格式，范围 [-1, 1]
        
        Args:
            audio: 音频数据（可能是 int16 或其他格式）
            
        Returns:
            float32 格式音频，范围 [-1, 1]
        """
        if audio.dtype == np.float32:
            # 检查是否已经在 [-1, 1] 范围
            if np.max(np.abs(audio)) <= 1.0:
                return audio
            else:
                # 可能是未归一化的 float32
                return audio / 32768.0
        
        if audio.dtype == np.int16:
            return audio.astype(np.float32) / 32768.0
        
        if audio.dtype == np.int32:
            return audio.astype(np.float32) / 2147483648.0
        
        # 其他格式，尝试直接转换
        return audio.astype(np.float32)
    
    @staticmethod
    def ensure_mono(audio: np.ndarray) -> np.ndarray:
        """
        确保音频为单声道
        
        Args:
            audio: 音频数据
            
        Returns:
            单声道音频
        """
        if audio.ndim == 1:
            return audio
        
        if audio.ndim == 2:
            # 取平均值转换为单声道
            return np.mean(audio, axis=0 if audio.shape[0] <= 2 else 1)
        
        return audio
    
    def preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        音频预处理流程
        
        1. 转换为 float32
        2. 确保单声道
        
        Args:
            audio: 原始音频数据
            
        Returns:
            预处理后的音频
        """
        audio = self.convert_to_float32(audio)
        audio = self.ensure_mono(audio)
        return audio
    
