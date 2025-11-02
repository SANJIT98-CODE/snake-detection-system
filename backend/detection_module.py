# detection_module.py

import cv2
import torch
import numpy as np
from ultralytics import YOLO
import logging
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import time
from config_module import ConfigManager
from alert_module import AlertManager
from video_saver_module import VideoSaver

@dataclass
class Detection:
    """Class to represent a detection result"""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    timestamp: float

class YOLODetector:
    """YOLO-based snake detection class"""
    
    def __init__(self, model_path: str, device: str = "auto", confidence_threshold: float = 0.5, 
                 iou_threshold: float = 0.4, target_classes: List[str] = None):
        self.logger = logging.getLogger(__name__)
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes or ["snake"]
        
        # Initialize device
        self.device = self._setup_device(device)
        
        # Load model
        self.model = self._load_model()
        
        # Performance tracking
        self.inference_times = []
        self.detection_count = 0
        
    def _setup_device(self, device: str) -> str:
        """Setup computation device"""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return device
    
    def _load_model(self) -> YOLO:
        """Load YOLOv9 model"""
        try:
            model = YOLO(self.model_path)
            model.to(self.device)
            self.logger.info(f"Model loaded successfully on {self.device}")
            return model
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Perform detection on a single frame"""
        start_time = time.time()
        
        try:
            # Run inference
            results = self.model(frame, 
                               conf=self.confidence_threshold,
                               iou=self.iou_threshold,
                               verbose=False)
            
            detections = []
            
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                        class_name = self.model.names[cls_id]
                        
                        # Filter by target classes if specified
                        if self.target_classes and class_name not in self.target_classes:
                            continue
                        
                        x1, y1, x2, y2 = map(int, box)
                        
                        detection = Detection(
                            bbox=(x1, y1, x2, y2),
                            confidence=float(conf),
                            class_id=int(cls_id),
                            class_name=class_name,
                            timestamp=time.time()
                        )
                        
                        detections.append(detection)
            
            # Update performance metrics
            inference_time = time.time() - start_time
            self.inference_times.append(inference_time)
            if len(detections) > 0:
                self.detection_count += 1
            
            # Keep only last 100 inference times for moving average
            if len(self.inference_times) > 100:
                self.inference_times = self.inference_times[-100:]
            
            return detections
            
        except Exception as e:
            self.logger.error(f"Detection failed: {e}")
            return []
    
    def draw_detections(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw detection boxes and labels on frame"""
        annotated_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # Draw label
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            
            # Background for text
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 0, 255), -1)
            
            # Text
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.inference_times:
            return {}
        
        return {
            "avg_inference_time": np.mean(self.inference_times),
            "min_inference_time": np.min(self.inference_times),
            "max_inference_time": np.max(self.inference_times),
            "fps_estimate": 1.0 / np.mean(self.inference_times),
            "total_detections": self.detection_count,
            "device": self.device
        }
class SnakeDetectionSystem:
     def __init__(self, config_path: str):
        self.config = ConfigManager(config_path).config
        self.detector = YOLODetector(
            model_path=self.config.model_path,
            device=self.config.device,
            confidence_threshold=self.config.detection.confidence_threshold,
            iou_threshold=self.config.detection.iou_threshold,
            target_classes=self.config.detection.target_classes
        )
        self.alert_manager = AlertManager(self.config.alert)
        self.video_saver = VideoSaver(self.config.video_saver)

     def run(self):
        """Run detection with GUI (OpenCV window display)."""
        cap = cv2.VideoCapture(self.config.camera.source)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = self.detector.detect(frame)
            annotated = self.detector.draw_detections(frame, detections)
            stats = self.detector.get_performance_stats()

            # Optional: trigger alerts or save video
            self.alert_manager.maybe_alert(detections)
            self.video_saver.add_frame(annotated)

            cv2.imshow("Snake Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

     def run_headless(self):
        """Run detection without GUI (useful for servers or logs)."""
        cap = cv2.VideoCapture(self.config.camera.source)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = self.detector.detect(frame)
            stats = self.detector.get_performance_stats()
            self.alert_manager.maybe_alert(detections)
            self.video_saver.add_frame(frame)

            # Log stats or send data to API
            print(stats)

        cap.release()
            