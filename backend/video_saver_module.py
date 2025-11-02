# video_saver_module.py

import cv2
import os
import threading
import time
import logging
from collections import deque
from typing import Optional, List
import numpy as np
from datetime import datetime

class VideoBuffer:
    """Circular buffer for video frames"""
    
    def __init__(self, max_size: int):
        self.buffer = deque(maxlen=max_size)
        self.lock = threading.Lock()
    
    def add_frame(self, frame: np.ndarray, timestamp: float):
        """Add frame to buffer"""
        with self.lock:
            self.buffer.append((frame.copy(), timestamp))
    
    def get_frames(self) -> List:
        """Get all frames from buffer"""
        with self.lock:
            return list(self.buffer)
    
    def clear(self):
        """Clear the buffer"""
        with self.lock:
            self.buffer.clear()

class VideoSaver:
    """Handles saving video clips when detections occur"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Create save directory
        os.makedirs(self.config.save_path, exist_ok=True)
        
        # Video buffer for pre-detection footage
        buffer_size = int(self.config.pre_detection_seconds * 30)  # Assuming 30 FPS
        self.frame_buffer = VideoBuffer(buffer_size)
        
        # Recording state
        self.is_recording = False
        self.current_writer = None
        self.recording_start_time = None
        self.current_filename = None
        
        # Post-detection recording
        self.post_detection_frames = 0
        self.max_post_frames = int(self.config.post_detection_seconds * 30)
        
    def add_frame(self, frame: np.ndarray):
        """Add frame to buffer (called for every frame)"""
        if not self.config.save_enabled:
            return
        
        current_time = time.time()
        
        # Always add to buffer for pre-detection footage
        self.frame_buffer.add_frame(frame, current_time)
        
        # If recording, write to video file
        if self.is_recording and self.current_writer is not None:
            try:
                self.current_writer.write(frame)
                
                # Check if we should stop recording
                if self.post_detection_frames > 0:
                    self.post_detection_frames -= 1
                    if self.post_detection_frames <= 0:
                        self._stop_recording()
                
                # Check max duration
                elif (current_time - self.recording_start_time) > self.config.max_clip_duration:
                    self._stop_recording()
                    
            except Exception as e:
                self.logger.error(f"Error writing frame: {e}")
                self._stop_recording()
    
    def start_recording(self, detections: List):
        """Start recording when detection occurs"""
        if not self.config.save_enabled or self.is_recording:
            return
        
        try:
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            detection_count = len(detections)
            self.current_filename = f"snake_detection_{timestamp}_{detection_count}snakes.{self.config.video_format}"
            full_path = os.path.join(self.config.save_path, self.current_filename)
            
            # Get buffered frames
            buffered_frames = self.frame_buffer.get_frames()
            
            if not buffered_frames:
                self.logger.warning("No buffered frames available")
                return
            
            # Get frame dimensions from first frame
            first_frame = buffered_frames[0][0]
            height, width = first_frame.shape[:2]
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*self.config.video_codec)
            self.current_writer = cv2.VideoWriter(
                full_path, fourcc, 30.0, (width, height)
            )
            
            if not self.current_writer.isOpened():
                self.logger.error("Failed to initialize video writer")
                return
            
            # Write buffered frames (pre-detection footage)
            for frame, frame_time in buffered_frames:
                self.current_writer.write(frame)
            
            self.is_recording = True
            self.recording_start_time = time.time()
            self.post_detection_frames = self.max_post_frames
            
            self.logger.info(f"Started recording: {self.current_filename}")
            
        except Exception as e:
            self.logger.error(f"Failed to start recording: {e}")
            self._cleanup_writer()
    
    def _stop_recording(self):
        """Stop current recording"""
        if not self.is_recording:
            return
        
        try:
            self.is_recording = False
            self.post_detection_frames = 0
            
            if self.current_writer:
                self.current_writer.release()
                self.current_writer = None
            
            if self.current_filename:
                file_path = os.path.join(self.config.save_path, self.current_filename)
                file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
                
                self.logger.info(f"Recording saved: {self.current_filename} ({file_size:.2f} MB)")
                self.current_filename = None
            
        except Exception as e:
            self.logger.error(f"Error stopping recording: {e}")
        
        finally:
            self._cleanup_writer()
    
    def _cleanup_writer(self):
        """Clean up video writer resources"""
        if self.current_writer:
            try:
                self.current_writer.release()
            except:
                pass
            self.current_writer = None
    
    def force_stop_recording(self):
        """Force stop recording (called when shutting down)"""
        if self.is_recording:
            self._stop_recording()
    
    def get_recording_status(self) -> dict:
        """Get current recording status"""
        return {
            "is_recording": self.is_recording,
            "current_file": self.current_filename,
            "recording_duration": (time.time() - self.recording_start_time) if self.recording_start_time else 0,
            "save_path": self.config.save_path
        }