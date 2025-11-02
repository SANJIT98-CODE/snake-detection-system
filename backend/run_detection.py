#!/usr/bin/env python3
"""
Snake Detection System - Standalone Main Entry Point
Run this script to start the snake detection system
"""

import sys
import argparse
import os
import cv2
import logging
import signal
import time
import threading
from typing import Optional
import numpy as np

# Import statements with error handling
try:
    from config_module import ConfigManager
    from detection_module import YOLODetector
    from alert_module import AlertManager  
    from video_saver_module import VideoSaver
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all module files are in the same directory:")
    print("- config_module.py")
    print("- detection_module.py") 
    print("- alert_module.py")
    print("- video_saver_module.py")
    print("- utils.py")
    sys.exit(1)

class SnakeDetectionSystem:
    """Main snake detection system coordinator"""
    
    def __init__(self, config_file: str = "config.json"):
        # Load configuration
        self.config_manager = ConfigManager(config_file)
        self.config = self.config_manager.config
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.detector: Optional[YOLODetector] = None
        self.alert_manager: Optional[AlertManager] = None
        self.video_saver: Optional[VideoSaver] = None
        self.camera = None
        
        # System state
        self.running = False
        self.stats = {
            "frames_processed": 0,
            "detections_count": 0,
            "alerts_triggered": 0,
            "videos_saved": 0,
            "start_time": None,
            "fps": 0.0
        }
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    def _setup_logging(self):
        """Setup logging configuration"""
        log_dir = os.path.dirname(self.config.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.stop()
        sys.exit(0)
    
    def initialize(self) -> bool:
        """Initialize all system components"""
        try:
            self.logger.info("Initializing Snake Detection System...")
            
            # Check if model file exists
            if not os.path.exists(self.config.model_path):
                raise Exception(f"Model file not found: {self.config.model_path}")
            
            # Initialize detector
            self.logger.info("Loading YOLO model...")
            self.detector = YOLODetector(
                model_path=self.config.model_path,
                device=self.config.device,
                confidence_threshold=self.config.detection.confidence_threshold,
                iou_threshold=self.config.detection.iou_threshold,
                target_classes=self.config.detection.target_classes
            )
            
            # Initialize alert manager
            self.logger.info("Setting up alert system...")
            self.alert_manager = AlertManager(self.config.alert)
            
            # Initialize video saver
            self.logger.info("Setting up video recording system...")
            self.video_saver = VideoSaver(self.config.video_saver)
            
            # Initialize camera
            self.logger.info("Connecting to camera...")
            self.camera = cv2.VideoCapture(self.config.camera.source)
            
            if not self.camera.isOpened():
                raise Exception(f"Failed to open camera source: {self.config.camera.source}")
            
            # Configure camera
            self.camera.set(cv2.CAP_PROP_FPS, self.config.camera.fps)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.resolution[0])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.resolution[1])
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, self.config.camera.buffer_size)
            
            self.logger.info("System initialization completed successfully!")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize system: {e}")
            return False
    
    def run(self):
        """Main detection loop with GUI"""
        if not self.initialize():
            return
        
        self.running = True
        self.stats["start_time"] = time.time()
        
        self.logger.info("Starting snake detection with GUI...")
        
        # Performance tracking
        fps_counter = 0
        fps_start_time = time.time()
        
        try:
            while self.running:
                # Read frame
                ret, frame = self.camera.read()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                # Add frame to video buffer
                self.video_saver.add_frame(frame)
                
                # Perform detection
                detections = self.detector.detect(frame)
                
                # Update statistics
                self.stats["frames_processed"] += 1
                fps_counter += 1
                
                if detections:
                    self.stats["detections_count"] += len(detections)
                    
                    # Trigger alerts - FIXED METHOD NAME
                    self.alert_manager.trigger_alert(detections, frame)
                    self.stats["alerts_triggered"] += 1
                    
                    # Start recording
                    self.video_saver.start_recording(detections)
                    self.stats["videos_saved"] += 1
                    
                    # Log detection
                    detection_info = [f"{d.class_name}({d.confidence:.2f})" for d in detections]
                    self.logger.warning(f"DETECTION: {', '.join(detection_info)}")
                
                # Display frame
                display_frame = self.detector.draw_detections(frame, detections)
                cv2.imshow('Snake Detection', display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._print_stats()
                
                # Calculate FPS every 30 frames
                if fps_counter >= 30:
                    current_time = time.time()
                    self.stats["fps"] = fps_counter / (current_time - fps_start_time)
                    fps_counter = 0
                    fps_start_time = current_time
                
        except KeyboardInterrupt:
            self.logger.info("Detection stopped by user")
        except Exception as e:
            self.logger.error(f"Error during detection: {e}")
        finally:
            self.stop()
    
    def run_headless(self):
        """Run detection without GUI"""
        if not self.initialize():
            return
        
        self.running = True
        self.stats["start_time"] = time.time()
        
        self.logger.info("Starting headless snake detection...")
        
        # Performance tracking
        fps_counter = 0
        fps_start_time = time.time()
        last_stats_time = time.time()
        
        try:
            while self.running:
                # Read frame
                ret, frame = self.camera.read()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                # Add frame to video buffer
                self.video_saver.add_frame(frame)
                
                # Perform detection
                detections = self.detector.detect(frame)
                
                # Update statistics
                self.stats["frames_processed"] += 1
                fps_counter += 1
                
                if detections:
                    self.stats["detections_count"] += len(detections)
                    
                    # Trigger alerts - FIXED METHOD NAME
                    self.alert_manager.trigger_alert(detections, frame)
                    self.stats["alerts_triggered"] += 1
                    
                    # Start recording
                    self.video_saver.start_recording(detections)
                    self.stats["videos_saved"] += 1
                    
                    # Log detection
                    detection_info = [f"{d.class_name}({d.confidence:.2f})" for d in detections]
                    self.logger.warning(f"DETECTION: {', '.join(detection_info)}")
                
                # Calculate FPS every 30 frames
                if fps_counter >= 30:
                    current_time = time.time()
                    self.stats["fps"] = fps_counter / (current_time - fps_start_time)
                    fps_counter = 0
                    fps_start_time = current_time
                
                # Print stats every 5 minutes
                if time.time() - last_stats_time > 300:
                    self._print_stats()
                    last_stats_time = time.time()
                
        except KeyboardInterrupt:
            self.logger.info("Detection stopped by user")
        except Exception as e:
            self.logger.error(f"Error during detection: {e}")
        finally:
            self.stop()
    
    def stop(self):
        """Stop the detection system"""
        self.logger.info("Stopping snake detection system...")
        self.running = False
        
        # Stop recording
        if self.video_saver:
            self.video_saver.force_stop_recording()
        
        # Stop alerts
        if self.alert_manager:
            self.alert_manager.stop_alert()
        
        # Release camera
        if self.camera:
            self.camera.release()
        
        # Close windows
        cv2.destroyAllWindows()
        
        # Print final statistics
        self._print_stats()
        
        self.logger.info("System stopped successfully")
    
    def _print_stats(self):
        """Print system statistics"""
        if self.stats["start_time"]:
            runtime = time.time() - self.stats["start_time"]
            runtime_str = f"{runtime/3600:.1f}h {(runtime%3600)/60:.1f}m {runtime%60:.1f}s"
        else:
            runtime_str = "N/A"
        
        print("\n" + "="*50)
        print("SNAKE DETECTION SYSTEM STATISTICS")
        print("="*50)
        print(f"Runtime: {runtime_str}")
        print(f"Frames Processed: {self.stats['frames_processed']:,}")
        print(f"Current FPS: {self.stats['fps']:.1f}")
        print(f"Detections: {self.stats['detections_count']}")
        print(f"Alerts Triggered: {self.stats['alerts_triggered']}")
        print(f"Videos Saved: {self.stats['videos_saved']}")
        
        # Detector performance stats
        if self.detector:
            perf_stats = self.detector.get_performance_stats()
            if perf_stats:
                print(f"Avg Inference Time: {perf_stats['avg_inference_time']*1000:.1f}ms")
                print(f"Model FPS Estimate: {perf_stats['fps_estimate']:.1f}")
                print(f"Device: {perf_stats['device']}")
        
        print("="*50 + "\n")

def main():
    """Main entry point for the snake detection system"""
    
    parser = argparse.ArgumentParser(description='Snake Detection System')
    parser.add_argument('--config', '-c', default='config.json', 
                       help='Configuration file path')
    parser.add_argument('--headless', action='store_true', 
                       help='Run without GUI (for server deployment)')
    parser.add_argument('--create-config', action='store_true', 
                       help='Create a sample configuration file and exit')
    
    args = parser.parse_args()
    
    if args.create_config:
        # Create sample configuration
        print("Creating sample configuration...")
        try:
            config_manager = ConfigManager(args.config)
            config_manager.save_config()  # This will create default config
            print(f"✓ Sample configuration created at: {args.config}")
            print("\nPlease edit the configuration file before running the system.")
            print("\nKey settings to update:")
            print("- model_path: Path to your YOLOv9 model file")
            print("- camera.source: Camera index (0) or video file path")
            print("- alert settings: Email, webhook, sound preferences")
            return
        except Exception as e:
            print(f"Error creating configuration: {e}")
            return
    
    try:
        # Initialize and run system
        print("Initializing Snake Detection System...")
        system = SnakeDetectionSystem(args.config)
        
        if args.headless:
            print("Starting in headless mode...")
            system.run_headless()
        else:
            print("Starting with GUI...")
            system.run()
            
    except KeyboardInterrupt:
        print("\nShutdown requested by user")
    except Exception as e:
        print(f"\nError: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure your YOLOv9 model file exists in the 'models/' directory")
        print("2. Check camera permissions and availability")
        print("3. Run 'python test_system.py' to diagnose issues")
        print("4. Run 'python run_detection.py --create-config' to create a config file")
        print("5. Check the log file for detailed error information")
        sys.exit(1)

if __name__ == "__main__":
    main()