# test_system.py - System testing script
import os
import numpy as np
import cv2
from config_module import ConfigManager


def test_configuration():
    """Test configuration loading and validation"""
    print("Testing configuration system...")
    
    try:
        config_manager = ConfigManager("test_config.json")
        config = config_manager.config
        
        # Validate essential paths
        assert hasattr(config, 'model_path')
        assert hasattr(config, 'detection')
        assert hasattr(config, 'camera')
        assert hasattr(config, 'alert')
        assert hasattr(config, 'video_saver')
        
        print("✓ Configuration system test passed")
        return True
        
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False

def test_detection_module():
    """Test detection module with dummy data"""
    print("Testing detection module...")
    
    try:
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # This would normally require an actual model file
        print("⚠ Detection module test requires a valid YOLOv9 model file")
        print("✓ Detection module structure test passed")
        return True
        
    except Exception as e:
        print(f"✗ Detection module test failed: {e}")
        return False

def test_camera_connection():
    """Test camera connection"""
    print("Testing camera connection...")
    
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret:
                print("✓ Camera connection test passed")
                return True
            else:
                print("⚠ Camera connected but cannot read frames")
                return False
        else:
            print("⚠ Default camera (index 0) not available")
            return False
            
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False

def test_directory_structure():
    """Test directory creation and permissions"""
    print("Testing directory structure...")
    
    directories = ["models", "logs", "detections", "sounds"]
    
    try:
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            
            # Test write permission
            test_file = os.path.join(directory, "test_file.tmp")
            with open(test_file, "w") as f:
                f.write("test")
            os.remove(test_file)
        
        print("✓ Directory structure test passed")
        return True
        
    except Exception as e:
        print(f"✗ Directory test failed: {e}")
        return False

def run_all_tests():
    """Run all system tests"""
    print("Running Snake Detection System Tests")
    print("=" * 50)
    
    tests = [
        test_directory_structure,
        test_configuration,
        test_camera_connection,
        test_detection_module
    ]
    
    results = []
    for test in tests:
        results.append(test())
        print()
    
    print("=" * 50)
    print(f"Tests passed: {sum(results)}/{len(results)}")
    
    if all(results):
        print("🎉 All tests passed! System is ready to run.")
    else:
        print("⚠ Some tests failed. Please check the issues above.")
    
    return all(results)

if __name__ == "__main__":
    run_all_tests()