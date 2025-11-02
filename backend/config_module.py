# config_module.py
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple

@dataclass
class DetectionConfig:
    """Configuration class for detection parameters"""
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.4
    target_classes: list = None
    input_size: Tuple[int, int] = (640, 640)
    
    def __post_init__(self):
        if self.target_classes is None:
            self.target_classes = ["snake"]

@dataclass
class CameraConfig:
    """Configuration class for camera parameters"""
    source: str = 0  # 0 for webcam, or path to video file, or RTSP URL
    fps: int = 30
    resolution: Tuple[int, int] = (1280, 720)
    buffer_size: int = 1

@dataclass
class AlertConfig:
    """Configuration class for alert parameters"""
    email_enabled: bool = False
    sms_enabled: bool = False
    sound_enabled: bool = True
    webhook_enabled: bool = False
    email_recipients: list = None
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    email_user: str = ""
    email_password: str = ""
    webhook_url: str = ""
    sound_file: str = "alert.wav"
    cooldown_seconds: int = 30
    
    def __post_init__(self):
        if self.email_recipients is None:
            self.email_recipients = []

@dataclass
class VideoSaverConfig:
    """Configuration class for video saving parameters"""
    save_enabled: bool = True
    save_path: str = "./detections"
    pre_detection_seconds: int = 5
    post_detection_seconds: int = 10
    max_clip_duration: int = 60
    video_format: str = "mp4"
    video_codec: str = "mp4v"
    compression_quality: int = 80

@dataclass
class SystemConfig:
    """Main system configuration"""
    model_path: str = "best.pt"
    device: str = "auto"  # auto, cpu, cuda, mps
    log_level: str = "INFO"
    log_file: str = "./logs/snake_detection.log"
    detection: DetectionConfig = None
    camera: CameraConfig = None
    alert: AlertConfig = None
    video_saver: VideoSaverConfig = None
    
    def __post_init__(self):
        if self.detection is None:
            self.detection = DetectionConfig()
        if self.camera is None:
            self.camera = CameraConfig()
        if self.alert is None:
            self.alert = AlertConfig()
        if self.video_saver is None:
            self.video_saver = VideoSaverConfig()

class ConfigManager:
    """Configuration manager for loading and saving configurations"""
    
    def __init__(self, config_file: str = None):
        # Guarantee a valid filename
        if not config_file or not config_file.strip():
            self.config_file = "config.json"
        else:
            self.config_file = config_file
        self.config = self.load_config()

    def load_config(self) -> SystemConfig:
        """Load configuration from file or create default"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    data = json.load(f)
                return self._dict_to_config(data)
            except Exception as e:
                print(f"Error loading config: {e}. Using default configuration.")
                return SystemConfig()
        else:
            config = SystemConfig()
            self.save_config(config)
            return config

    def save_config(self, config: SystemConfig = None):
        """Save configuration to file"""
        if config is None:
            config = self.config

        # Extract directory from the filename
        dirpath = os.path.dirname(self.config_file)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)

        try:
            with open(self.config_file, 'w') as f:
                json.dump(asdict(config), f, indent=4)
        except Exception as e:
            print(f"Error saving config: {e}")

    
    def _dict_to_config(self, data: Dict[str, Any]) -> SystemConfig:
        """Convert dictionary to SystemConfig object"""
        detection_data = data.get('detection', {})
        camera_data = data.get('camera', {})
        alert_data = data.get('alert', {})
        video_saver_data = data.get('video_saver', {})
        
        return SystemConfig(
            model_path=data.get('model_path', "./models/snake_yolov9.pt"),
            device=data.get('device', "auto"),
            log_level=data.get('log_level', "INFO"),
            log_file=data.get('log_file', "./logs/snake_detection.log"),
            detection=DetectionConfig(**detection_data),
            camera=CameraConfig(**camera_data),
            alert=AlertConfig(**alert_data),
            video_saver=VideoSaverConfig(**video_saver_data)
        )