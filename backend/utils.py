# utils.py - Utility functions

import os
import json
import cv2
import logging
from typing import Tuple, List, Dict, Any
import numpy as np
from datetime import datetime

def setup_logging(log_file: str, log_level: str = "INFO"):
    """Setup logging configuration"""
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def validate_model_file(model_path: str) -> bool:
    """Validate if model file exists and is accessible"""
    if not os.path.exists(model_path):
        return False
    
    # Check file size (should be > 1MB for a valid model)
    try:
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        return size_mb > 1.0
    except:
        return False

def validate_camera_source(source) -> bool:
    """Validate camera source"""
    try:
        if isinstance(source, int):
            # Webcam index
            cap = cv2.VideoCapture(source)
            ret = cap.isOpened()
            cap.release()
            return ret
        elif isinstance(source, str):
            if source.startswith(('http://', 'https://', 'rtsp://', 'rtmp://')):
                # Network stream
                cap = cv2.VideoCapture(source)
                ret = cap.isOpened()
                cap.release()
                return ret
            else:
                # Video file
                return os.path.exists(source)
        return False
    except:
        return False

def get_system_info() -> Dict[str, Any]:
    """Get system information for diagnostics"""
    import platform
    import psutil
    
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "disk_free_gb": round(psutil.disk_usage('/').free / (1024**3), 2),
    }
    
    # GPU information
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except:
        info["torch_available"] = False
    
    return info

def create_sample_config() -> Dict[str, Any]:
    """Create a sample configuration dictionary"""
    return {
        "model_path": "./models/snake_yolov9.pt",
        "device": "auto",
        "log_level": "INFO", 
        "log_file": "./logs/snake_detection.log",
        "detection": {
            "confidence_threshold": 0.5,
            "iou_threshold": 0.4,
            "target_classes": ["snake"],
            "input_size": [640, 640]
        },
        "camera": {
            "source": 0,
            "fps": 30,
            "resolution": [1280, 720],
            "buffer_size": 1
        },
        "alert": {
            "email_enabled": False,
            "sms_enabled": False, 
            "sound_enabled": True,
            "webhook_enabled": False,
            "email_recipients": [],
            "smtp_server": "smtp.gmail.com",
            "smtp_port": 587,
            "email_user": "",
            "email_password": "",
            "webhook_url": "",
            "sound_file": "./sounds/alert.wav",
            "cooldown_seconds": 30
        },
        "video_saver": {
            "save_enabled": True,
            "save_path": "./detections", 
            "pre_detection_seconds": 5,
            "post_detection_seconds": 10,
            "max_clip_duration": 60,
            "video_format": "mp4",
            "video_codec": "mp4v",
            "compression_quality": 80
        }
    }

def format_detection_summary(detections: List) -> str:
    """Format detection results for logging"""
    if not detections:
        return "No detections"
    
    summary = []
    class_counts = {}
    
    for detection in detections:
        class_name = detection.class_name
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    for class_name, count in class_counts.items():
        if count == 1:
            summary.append(f"1 {class_name}")
        else:
            summary.append(f"{count} {class_name}s")
    
    return ", ".join(summary)

def calculate_bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    """Calculate bounding box area"""
    x1, y1, x2, y2 = bbox
    return (x2 - x1) * (y2 - y1)

def resize_image_maintain_aspect(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize image while maintaining aspect ratio"""
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    
    # Calculate new dimensions
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h))
    
    # Create canvas and center image
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas