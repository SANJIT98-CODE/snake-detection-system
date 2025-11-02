# setup_environment.py - Environment setup script

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    requirements = [
        "opencv-python>=4.8.0",
        "torch>=2.0.0", 
        "torchvision>=0.15.0",
        "ultralytics>=8.0.0",
        "numpy>=1.21.0",
        "pygame>=2.0.0",
        "requests>=2.28.0",
        "Pillow>=9.0.0"
    ]
    
    print("Installing required packages...")
    for requirement in requirements:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", requirement])
            print(f"✓ Installed {requirement}")
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {requirement}")
    
    print("Installation complete!")

def create_directories():
    """Create necessary directories"""
    directories = [
        "models",
        "logs", 
        "detections",
        "sounds"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def download_sample_alert_sound():
    """Create a simple alert sound file"""
    try:
        import pygame
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        
        # Generate a simple beep sound
        import numpy as np
        duration = 2.0  # seconds
        sample_rate = 22050
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        
        # Generate a beep pattern
        frequency = 800  # Hz
        wave = np.sin(frequency * 2 * np.pi * t) * 0.3
        
        # Add some variation
        for i in range(0, len(wave), sample_rate // 4):
            end = min(i + sample_rate // 8, len(wave))
            wave[i:end] *= 0.5
        
        # Convert to 16-bit integers
        wave = (wave * 32767).astype(np.int16)
        
        # Save as wav file
        import wave as wav_module
        with wav_module.open("sounds/alert.wav", "w") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(wave.tobytes())
        
        print("✓ Created sample alert sound: sounds/alert.wav")
        
    except Exception as e:
        print(f"⚠ Could not create alert sound: {e}")

if __name__ == "__main__":
    print("Setting up Snake Detection System environment...")
    print("=" * 50)
    
    create_directories()
    install_requirements()
    download_sample_alert_sound()
    
    print("\n" + "=" * 50)
    print("Environment setup complete!")
    print("\nNext steps:")
    print("1. Place your YOLOv9 model in the 'models/' directory")
    print("2. Run: python run_detection.py --create-config")
    print("3. Edit the configuration file as needed")
    print("4. Run: python run_detection.py")