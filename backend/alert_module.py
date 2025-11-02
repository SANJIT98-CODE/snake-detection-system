# alert_module.py

import smtplib
import requests
import pygame
import threading
import time
import logging
import numpy as np
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from typing import List, Optional
import cv2
import os

class AlertManager:
    """Manages different types of alerts for snake detection"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.last_alert_time = 0
        self.alert_active = False
        
        # Initialize pygame for sound alerts
        if self.config.sound_enabled:
            try:
                pygame.mixer.init()
                self.logger.info("Sound alert system initialized")
            except Exception as e:
                self.logger.error(f"Failed to initialize sound system: {e}")
                self.config.sound_enabled = False
    
    def should_trigger_alert(self) -> bool:
        """Check if enough time has passed since last alert"""
        current_time = time.time()
        return (current_time - self.last_alert_time) >= self.config.cooldown_seconds
    
    def trigger_alert(self, detections: List, frame: Optional[np.ndarray] = None):
        """Trigger all enabled alert types"""
        if not self.should_trigger_alert():
            return
        
        self.last_alert_time = time.time()
        self.alert_active = True
        
        detection_info = {
            "count": len(detections),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "detections": [
                {
                    "class": det.class_name,
                    "confidence": det.confidence,
                    "bbox": det.bbox
                } for det in detections
            ]
        }
        
        # Trigger alerts in separate threads to avoid blocking
        if self.config.sound_enabled:
            threading.Thread(target=self._sound_alert, daemon=True).start()
        
        if self.config.email_enabled and self.config.email_recipients:
            threading.Thread(target=self._email_alert, 
                           args=(detection_info, frame), daemon=True).start()
        
        if self.config.webhook_enabled and self.config.webhook_url:
            threading.Thread(target=self._webhook_alert, 
                           args=(detection_info,), daemon=True).start()
        
        self.logger.warning(f"SNAKE DETECTED! Count: {len(detections)} at {detection_info['timestamp']}")
    
    def _sound_alert(self):
        """Play sound alert"""
        try:
            if os.path.exists(self.config.sound_file):
                pygame.mixer.music.load(self.config.sound_file)
                pygame.mixer.music.play()
                # Play for a few seconds
                time.sleep(3)
            else:
                # Generate beep sound if no sound file
                for _ in range(5):
                    print("\a")  # System beep
                    time.sleep(0.5)
        except Exception as e:
            self.logger.error(f"Sound alert failed: {e}")
    
    def _email_alert(self, detection_info: dict, frame: Optional[np.ndarray] = None):
        """Send email alert"""
        try:
            msg = MimeMultipart()
            msg['From'] = self.config.email_user
            msg['To'] = ', '.join(self.config.email_recipients)
            msg['Subject'] = f"🐍 SNAKE DETECTED - {detection_info['timestamp']}"
            
            # Email body
            body = f"""
            SNAKE DETECTION ALERT
            
            Time: {detection_info['timestamp']}
            Number of snakes detected: {detection_info['count']}
            
            Detection Details:
            """
            
            for i, det in enumerate(detection_info['detections'], 1):
                body += f"\n{i}. {det['class']} (Confidence: {det['confidence']:.2f})"
            
            body += "\n\nPlease check the area immediately for safety."
            
            msg.attach(MimeText(body, 'plain'))
            
            # Attach image if available
            if frame is not None:
                try:
                    _, buffer = cv2.imencode('.jpg', frame)
                    img = MimeImage(buffer.tobytes())
                    img.add_header('Content-Disposition', 'attachment', filename='detection.jpg')
                    msg.attach(img)
                except Exception as e:
                    self.logger.error(f"Failed to attach image: {e}")
            
            # Send email
            server = smtplib.SMTP(self.config.smtp_server, self.config.smtp_port)
            server.starttls()
            server.login(self.config.email_user, self.config.email_password)
            
            for recipient in self.config.email_recipients:
                server.send_message(msg)
            
            server.quit()
            self.logger.info("Email alert sent successfully")
            
        except Exception as e:
            self.logger.error(f"Email alert failed: {e}")
    
    def _webhook_alert(self, detection_info: dict):
        """Send webhook alert"""
        try:
            payload = {
                "alert_type": "snake_detection",
                "timestamp": detection_info['timestamp'],
                "detection_count": detection_info['count'],
                "detections": detection_info['detections']
            }
            
            response = requests.post(
                self.config.webhook_url,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                self.logger.info("Webhook alert sent successfully")
            else:
                self.logger.error(f"Webhook failed with status: {response.status_code}")
                
        except Exception as e:
            self.logger.error(f"Webhook alert failed: {e}")
    
    def stop_alert(self):
        """Stop any ongoing alerts"""
        self.alert_active = False
        if self.config.sound_enabled:
            try:
                pygame.mixer.music.stop()
            except:
                pass