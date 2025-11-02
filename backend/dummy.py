import os
import cv2
import time
import threading
import glob
import tempfile
from datetime import datetime
from collections import deque

from flask import Flask, jsonify, Response, send_from_directory, send_file
from flask_cors import CORS
from flask_socketio import SocketIO
from ultralytics import YOLO
from werkzeug.utils import safe_join
import socketio
import engineio
import numpy as np
import subprocess
import mimetypes 

import sys
import json

# 🧩 Set up safe base directory for video storage

from pathlib import Path
from datetime import timedelta

# Store all videos in user's Documents/SnakeDetection/
BASE_VIDEO_DIR = Path.home() / "Documents" / "SnakeDetection"
CLIPS_DIR = BASE_VIDEO_DIR / "clips"
DETECTIONS_DIR = BASE_VIDEO_DIR / "detections"

# Ensure folders exist
os.makedirs(CLIPS_DIR, exist_ok=True)
os.makedirs(DETECTIONS_DIR, exist_ok=True)

# --------------------------------------------------
# 🧹 Auto-delete videos older than 24 hours
# --------------------------------------------------
def cleanup_old_videos(folder_path, retention_hours=24):
    now = time.time()
    retention_seconds = retention_hours * 3600

    for file in folder_path.glob("*.mp4"):
        if file.is_file():
            file_age = now - file.stat().st_mtime
            if file_age > retention_seconds:
                try:
                    file.unlink()
                    print(f"[CLEANUP] Deleted old video: {file}")
                except Exception as e:
                    print(f"[CLEANUP ERROR] {file}: {e}")

# Run cleanup once at startup
cleanup_old_videos(CLIPS_DIR)
cleanup_old_videos(DETECTIONS_DIR)

print(f"[INFO] Using persistent storage at: {BASE_VIDEO_DIR}")
print(f"[INFO] Clips directory: {CLIPS_DIR}")
print(f"[INFO] Detections directory: {DETECTIONS_DIR}")


def resource_path(relative_path):
    """Get absolute path to resource, works for dev and PyInstaller bundle"""
    if hasattr(sys, '_MEIPASS'):
        # Running from PyInstaller bundle
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

# -------------------------
# Load Config JSON (with resource paths fixed)
# -------------------------

with open(resource_path("config.json"), "r") as f:
    config = json.load(f)

# Fix all resource paths so they work in EXE
config["model_path"] = resource_path(config["model_path"])
config["alert"]["sound_file"] = resource_path(config["alert"]["sound_file"])
config["log_file"] = resource_path(config["log_file"])

# Get absolute path of backend folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# -------------------------
# Flask & Socket Setup (must come BEFORE routes!)
# -------------------------
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# -------------------------
# Video Diagnostics Route
# -------------------------
@app.route("/api/video-info/<filename>", methods=["GET"])
def get_video_info(filename):
    """Get video file information for debugging"""
    try:
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({"error": "Invalid filename"}), 400
            
        file_path = os.path.join(config["clips_dir"], filename)
        if not os.path.exists(file_path):
            return jsonify({"error": "File not found"}), 404
            
        file_stats = os.stat(file_path)
        
        video_info = {
            "filename": filename,
            "file_size": file_stats.st_size,
            "modified_time": datetime.fromtimestamp(file_stats.st_mtime).isoformat(),
            "extension": filename.lower().split('.')[-1] if '.' in filename else 'unknown'
        }
        
        try:
            cap = cv2.VideoCapture(file_path)
            if cap.isOpened():
                video_info.update({
                    "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps": cap.get(cv2.CAP_PROP_FPS),
                    "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                    "duration_seconds": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / max(cap.get(cv2.CAP_PROP_FPS), 1),
                    "codec": int(cap.get(cv2.CAP_PROP_FOURCC))
                })
            cap.release()
        except Exception as e:
            video_info["opencv_error"] = str(e)
            
        return jsonify(video_info)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------
# Globals & Config
# -------------------------
lock = threading.Lock()
is_camera_on = False
is_detecting = False
camera = None
current_frame = None
detections = []
frame_buffer = deque(maxlen=60)  # Pre-roll buffer ~2 sec

config["confidence_threshold"] = 0.5
config["fps"] = 30
config["clip_duration"] = 10
config["clip_retention_days"] = 1
# Always save and serve from user Documents/SnakeDetection
config["clips_dir"] = str(CLIPS_DIR)
config["detections_dir"] = str(DETECTIONS_DIR)


stats = {
    "total_detections": 0,
    "session_detections": 0,
    "average_confidence": 0.0,
    "last_detection_time": None
}

os.makedirs(config["clips_dir"], exist_ok=True)

CAMERA_INDEX = 1
CV_BACKEND = cv2.CAP_AVFOUNDATION

yolo_model = YOLO(config["model_path"])

# -------------------------
# Camera Handling
# -------------------------
def test_camera_availability():
    print("[INFO] Testing camera availability...")
    test_camera = None
    try:
        test_camera = cv2.VideoCapture(CAMERA_INDEX, CV_BACKEND)
        if not test_camera.isOpened():
            test_camera.release()
            test_camera = cv2.VideoCapture(CAMERA_INDEX)
            if not test_camera.isOpened():
                print(f"[ERROR] Camera {CAMERA_INDEX} not available")
                return False
        ret, frame = test_camera.read()
        if ret:
            h, w = frame.shape[:2]
            print(f"[INFO] Camera resolution: {w}x{h}")
            return True
        else:
            print("[WARNING] Camera opened but cannot read frames")
            return False
    except Exception as e:
        print(f"[ERROR] Camera test failed: {e}")
        return False
    finally:
        if test_camera:
            test_camera.release()

def initialize_camera():
    global camera
    try:
        # This check is important to prevent re-initializing an open camera
        if camera and camera.isOpened():
             print("[WARNING] Camera is already initialized.")
             return True

        camera = cv2.VideoCapture(CAMERA_INDEX, CV_BACKEND)
        if not camera.isOpened():
            camera = cv2.VideoCapture(CAMERA_INDEX)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_FPS, config["fps"])
            actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = camera.get(cv2.CAP_PROP_FPS)
            print(f"[INFO] Camera initialized: {actual_width}x{actual_height} @ {actual_fps}fps")
            ret, test_frame = camera.read()
            if ret:
                print("[INFO] Camera frame test successful")
                return True
            else:
                print("[ERROR] Camera opened but cannot read frames")
                camera.release()
                camera = None
                return False
        else:
            print("[ERROR] Failed to open camera")
            camera = None # Ensure camera is None if it fails
            return False
    except Exception as e:
        print(f"[ERROR] Camera initialization failed: {e}")
        if camera:
            camera.release()
        camera = None
        return False

# -------------------------
# Video Streaming
# -------------------------
def generate_frames():
    global camera, current_frame, detections
    while is_camera_on and camera and camera.isOpened():
        ret, frame = camera.read()
        if not ret:
            print("[WARNING] Failed to read frame from camera.")
            time.sleep(0.1) # Avoid busy-looping on error
            continue
        current_frame = frame.copy()
        with lock:
            local_dets = list(detections)
        for det in local_dets:
            x1, y1, x2, y2 = map(int, det["bbox"])
            conf = det["confidence"]
            label = f'{det.get("class_name", "snake")} {conf*100:.1f}%'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 190, 0), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1-24)), (x1 + tw + 8, y1), (0, 190, 0), -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    print("[INFO] generate_frames loop has exited.")


@app.route("/video_feed")
def video_feed():
    if not is_camera_on:
        return jsonify({"error": "Camera is OFF"}), 400
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

# -------------------------
# Recording Helpers
# -------------------------
recording = False
video_writer = None
segment_start_time = None
session_base_ts = None
segment_index = 0
last_segment_filename = None

def get_best_codec():
    import platform
    system = platform.system().lower()
    if system == 'darwin':
        test_codecs = [
            (cv2.VideoWriter_fourcc(*'mp4v'), '.mp4'),
            (cv2.VideoWriter_fourcc(*'avc1'), '.mp4'),
        ]
    elif system == 'windows':
        test_codecs = [
            (cv2.VideoWriter_fourcc(*'mp4v'), '.mp4'),
            (cv2.VideoWriter_fourcc(*'XVID'), '.avi'),
        ]
    else:
        test_codecs = [
            (cv2.VideoWriter_fourcc(*'mp4v'), '.mp4'),
            (cv2.VideoWriter_fourcc(*'XVID'), '.avi'),
        ]
    for fourcc, ext in test_codecs:
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
                test_filename = tmp_file.name
            test_width, test_height = 640, 480
            test_fps = 30
            test_writer = cv2.VideoWriter(test_filename, fourcc, test_fps, (test_width, test_height))
            if test_writer.isOpened():
                test_frame = (np.zeros((test_height, test_width, 3), dtype=np.uint8))
                for _ in range(10):
                    test_writer.write(test_frame)
                test_writer.release()
                if os.path.exists(test_filename) and os.path.getsize(test_filename) > 2000:
                    os.remove(test_filename)
                    print(f"[INFO] Using codec: {fourcc} with extension: {ext}")
                    return fourcc, ext
            test_writer.release()
            if os.path.exists(test_filename):
                os.remove(test_filename)
        except Exception as e:
            continue
    print("[WARNING] No H.264/MPEG-4 codec found, using MJPG fallback")
    return cv2.VideoWriter_fourcc(*'MJPG'), '.avi'


# -------------------------
# Open a new segment for recording
# -------------------------
def _open_new_segment(frames):
    """
    Start a new video segment and write the given pre-roll frames.
    The final file will be converted to H.264 for browser compatibility.
    """
    global video_writer, segment_start_time, session_base_ts, segment_index, last_segment_filename

    if session_base_ts is None:
        session_base_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        segment_index = 0

    segment_index += 1
    fname = f"snake_{session_base_ts}_part{segment_index:02d}.mp4"
    temp_path = os.path.join(config["clips_dir"], f"temp_{fname}")
    final_path = os.path.join(config["clips_dir"], fname)

    if frames:
        h, w = frames[0].shape[:2]
        # Ensure dimensions are even
        w -= w % 2
        h -= h % 2

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # temporary codec
        fps = config["fps"]
        video_writer = cv2.VideoWriter(temp_path, fourcc, fps, (w, h))
        if not video_writer.isOpened():
            print(f"[ERROR] Failed to open VideoWriter for segment {fname}")
            return

        segment_start_time = time.time()
        last_segment_filename = fname

        # Write pre-roll frames
        for f in frames:
            frame_to_write = cv2.resize(f, (w, h)) if f.shape[:2] != (h, w) else f
            video_writer.write(frame_to_write)

        print(f"[INFO] Started new segment: {fname} ({w}x{h})")


# -------------------------
# Close current segment and convert to H.264
# -------------------------
# -------------------------
# Close current segment and convert to H.264
# -------------------------
FFMPEG_PATH = "/opt/homebrew/bin/ffmpeg"  # absolute path to ffmpeg

def _close_segment(emit_event=True):
    """
    Close the current segment and convert it to H.264 for browser compatibility.
    """
    global video_writer, last_segment_filename

    if video_writer:
        video_writer.release()
        video_writer = None

        temp_path = os.path.join(config["clips_dir"], f"temp_{last_segment_filename}")
        final_path = os.path.join(config["clips_dir"], last_segment_filename)

        if not os.path.exists(temp_path):
            print(f"[ERROR] Temp segment file not found: {temp_path}")
            return

        if not os.path.exists(FFMPEG_PATH):
            print(f"[ERROR] ffmpeg not found at {FFMPEG_PATH}, cannot convert segment.")
            # Fallback: just rename temp to final
            os.rename(temp_path, final_path)
            return

        # Convert to H.264 using ffmpeg
        try:
            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = subprocess.CREATE_NO_WINDOW

            subprocess.run([
                FFMPEG_PATH, "-y", "-i", temp_path,
                "-c:v", "libx264",
                "-preset", "fast",
                "-pix_fmt", "yuv420p",
                final_path
            ], check=True, creationflags=creation_flags)

            os.remove(temp_path)  # remove temporary file
            print(f"[INFO] Segment converted to H.264: {last_segment_filename}")

        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"[ERROR] FFmpeg conversion failed for {last_segment_filename}: {e}")
            # Fallback: rename temp file to final path
            if os.path.exists(temp_path):
                os.rename(temp_path, final_path)
                print(f"[WARNING] Renamed temp file to final path as fallback.")

        # Emit event to frontend
        if emit_event and last_segment_filename:
            socketio.emit("detection_update", {
                "status": "snake_detected",
                "timestamp": datetime.now().isoformat(),
                "clip": last_segment_filename,
            })

def _stop_recording():
    global recording, session_base_ts, segment_index, segment_start_time
    _close_segment(emit_event=True)
    recording = False
    session_base_ts = None
    segment_index = 0
    segment_start_time = None

# -------------------------
# Detection Loop
# -------------------------
last_detection_status = None

def detection_loop():
    global is_detecting, current_frame, detections, recording, video_writer, segment_start_time, last_detection_status
    conf_sum = 0.0
    conf_count = 0
    print("[INFO] Detection loop started")
    while True:
        if not is_detecting:
            break
        if current_frame is None:
            time.sleep(0.03)
            continue
        frame_buffer.append(current_frame.copy())
        try:
            results = yolo_model(current_frame)[0]
        except Exception as e:
            print(f"[ERROR] YOLO inference failed: {e}")
            time.sleep(0.1)
            continue
        found = []
        max_conf = 0.0
        for r in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = r
            if conf >= config["confidence_threshold"]:
                try:
                    name = yolo_model.model.names[int(cls)] if hasattr(yolo_model, "model") else "snake"
                except:
                    name = "snake"
                found.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(conf),
                    "class_id": int(cls),
                    "class_name": name
                })
                if conf > max_conf:
                    max_conf = float(conf)
        if not is_detecting:
            with lock:
                detections = []
            break
        with lock:
            detections = found
        if found:
            stats["total_detections"] += 1
            stats["session_detections"] += 1
            stats["last_detection_time"] = datetime.now().isoformat()
            conf_sum += max_conf
            conf_count += 1
            stats["average_confidence"] = round(conf_sum / max(1, conf_count), 4)
            if not recording:
                recording = True
                _open_new_segment(list(frame_buffer))
            if video_writer and video_writer.isOpened() and current_frame is not None:
                h, w = current_frame.shape[:2]
                w -= w % 2
                h -= h % 2
                frame_to_write = cv2.resize(current_frame, (w, h)) if current_frame.shape[:2] != (h, w) else current_frame
                video_writer.write(frame_to_write)
            if segment_start_time is None:
                segment_start_time = time.time()
            if time.time() - segment_start_time >= config["clip_duration"]:
                _close_segment(emit_event=True)
                _open_new_segment(list(frame_buffer))
            if is_detecting:
                socketio.emit("detection_update", {
                    "status": "snake_detected",
                    "confidence": max_conf,
                    "timestamp": datetime.now().isoformat(),
                    "detection_count": len(found),
                    "boxes": [
                        {
                            "x": int(det["bbox"][0]),
                            "y": int(det["bbox"][1]),
                            "width": int(det["bbox"][2] - det["bbox"][0]),
                            "height": int(det["bbox"][3] - det["bbox"][1]),
                            "confidence": det["confidence"]
                        }
                        for det in found
                    ]
                })
                last_detection_status = "snake_detected"
        else:
            if recording:
                _stop_recording()
            if is_detecting and last_detection_status != "no_detection":
                socketio.emit("detection_update", {
                    "status": "no_detection",
                    "timestamp": datetime.now().isoformat()
                })
                last_detection_status = "no_detection"
        time.sleep(0.08)
    try:
        if recording:
            _stop_recording()
    except Exception as e:
        print(f"[ERROR] Failed to stop recording: {e}")
    with lock:
        detections = []
    try:
        socketio.emit("detection_update", {"status": "stopped"})
    except Exception as e:
        print(f"[ERROR] Failed to emit stopped status: {e}")

# -------------------------
# API Routes
# -------------------------
@app.route("/api/status", methods=["GET"])
def api_status():
    """Return the current status of the application."""
    return jsonify({
        "is_camera_on": is_camera_on,
        "is_detecting": is_detecting,
        "stats": stats
    })

@app.route("/api/camera/on", methods=["POST"])
def api_camera_on():
    global is_camera_on
    if is_camera_on:
        return jsonify({"error": "Camera already ON"}), 400
    if not initialize_camera():
        return jsonify({"error": "Failed to open camera"}), 500
    is_camera_on = True
    print("[INFO] Camera turned ON")
    return jsonify({"success": True, "message": "Camera turned ON"})

# ✨ MODIFIED FUNCTION ✨
@app.route("/api/camera/off", methods=["POST"])
def api_camera_off():
    global is_camera_on, is_detecting, detections, camera
    if not is_camera_on:
        return jsonify({"error": "Camera already OFF"}), 400

    # Step 1: Signal all loops to stop.
    # This is the most crucial part. The `generate_frames` loop will see `is_camera_on`
    # is false and will exit gracefully.
    print("[INFO] Shutting down camera...")
    is_detecting = False
    is_camera_on = False

    # Step 2: Give threads a moment to finish their current loop and exit.
    time.sleep(0.2)  # A small delay to prevent a race condition.

    # Step 3: Now that loops are stopped, it's safe to release the hardware.
    if camera:
        camera.release()
        camera = None
        print("[INFO] Camera hardware released.")

    # Step 4: Clean up other states.
    with lock:
        detections = []
    
    if recording:
        try:
            _stop_recording()
        except Exception as e:
            print(f"[ERROR] Failed to stop recording during camera off: {e}")

    try:
        socketio.emit("detection_update", {"status": "stopped"})
    except Exception as e:
        print(f"[ERROR] Failed to emit stopped status during camera off: {e}")

    print("[INFO] Camera turned OFF")
    return jsonify({"success": True, "message": "Camera turned OFF"})


@app.route("/api/start-detection", methods=["POST"])
def api_start_detection():
    global is_detecting
    if not is_camera_on:
        return jsonify({"error": "Camera must be ON first"}), 400
    if is_detecting:
        return jsonify({"error": "Detection already running"}), 400
    is_detecting = True
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    print("[INFO] Detection started")
    return jsonify({"success": True})

@app.route("/api/stop-detection", methods=["POST"])
def api_stop_detection():
    global is_detecting
    if not is_detecting:
        return jsonify({"error": "Detection not running"}), 400
    is_detecting = False
    print("[INFO] Detection stopped")
    return jsonify({"success": True})

@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(stats)

# -------------------------
# Serve saved clips list
# -------------------------
@app.route("/api/clips", methods=["GET"])
def get_saved_clips():
    """Return JSON list of saved clips with metadata"""
    clips = []
    for file_path in sorted(glob.glob(os.path.join(config["clips_dir"], "*")), reverse=True):
        filename = os.path.basename(file_path)
        try:
            stats_info = os.stat(file_path)
            clips.append({
                "filename": filename,
                "size_bytes": stats_info.st_size,
                "modified_time": datetime.fromtimestamp(stats_info.st_mtime).isoformat()
            })
        except:
            continue
    return jsonify(clips)

# -------------------------
# Serve individual clip files
# -------------------------
# -------------------------
# Serve individual clip files (works for both binary & dev)
# -------------------------
@app.route('/clips/<path:filename>')
def serve_clip_file(filename):
    """Serve video clips from persistent Documents/SnakeDetection/clips"""
    safe_filename = os.path.basename(filename)
    file_path = CLIPS_DIR / safe_filename

    if not file_path.exists():
        print(f"[ERROR] Clip not found: {file_path}")
        return jsonify({"error": "File not found"}), 404

    mimetype, _ = mimetypes.guess_type(str(file_path))
    if not mimetype:
        mimetype = "video/mp4"

    print(f"[INFO] Serving clip: {file_path}")
    return send_file(str(file_path), mimetype=mimetype)
# -------------------------
# Cleanup Scheduler (delete old clips)
# -------------------------
def cleanup_scheduler():
    while True:
        now = time.time()
        for target_dir in [str(CLIPS_DIR), str(DETECTIONS_DIR)]:
            if not os.path.exists(target_dir):
                continue
            for file_path in glob.glob(os.path.join(target_dir, "*")):
                try:
                    if now - os.path.getmtime(file_path) > config["clip_retention_days"] * 86400:
                        os.remove(file_path)
                        print(f"[CLEANUP] Deleted old file: {file_path}")
                except Exception as e:
                    print(f"[CLEANUP ERROR] {e}")
                    continue
        time.sleep(3600)  # Check once per hour
# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    print("[INFO] Starting Snake Detection Backend")
    print(f"[INFO] Clips directory: {config['clips_dir']}")
    print(f"[INFO] Camera index: {CAMERA_INDEX}")
    print(f"[INFO] Confidence threshold: {config['confidence_threshold']}")
    
    cleanup_thread = threading.Thread(target=cleanup_scheduler, daemon=True)
    cleanup_thread.start()
    
    socketio.run(app, host="0.0.0.0", port=5001, allow_unsafe_werkzeug=True)
