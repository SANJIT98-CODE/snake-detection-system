import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  Play,
  Square,
  Camera,
  AlertTriangle,
  Download,
  Shield,
  Eye,
  Volume2,
  VolumeX,
  Power,
  Video
} from "lucide-react";
import io from "socket.io-client";

const SOCKET_URL = "http://localhost:5001";
const API_BASE = "http://localhost:5001";

const getVideoErrorMessage = (code) => {
  switch (code) {
    case 1: return "MEDIA_ERR_ABORTED: Fetch aborted by user/OS";
    case 2: return "MEDIA_ERR_NETWORK: Network error while fetching video";
    case 3: return "MEDIA_ERR_DECODE: Video decoding failed";
    case 4: return "MEDIA_ERR_SRC_NOT_SUPPORTED: Unsupported format or bad source";
    default: return "Unknown video error";
  }
};

const SnakeDetectionApp = () => {
  const [isDetecting, setIsDetecting] = useState(false);
  const [isCameraOn, setIsCameraOn] = useState(false);
  const [detectionStatus, setDetectionStatus] = useState("idle");
  const [snakePresent, setSnakePresent] = useState(false);
  const [savedClips, setSavedClips] = useState([]);
  const [currentClip, setCurrentClip] = useState(null);
  const [logs, setLogs] = useState([]);
  const [audioOn, setAudioOn] = useState(true);
  const [stats, setStats] = useState({});
  
  const socketRef = useRef(null);
  const logsEndRef = useRef(null);
  const savedVideoRef = useRef(null);
  const audioContextRef = useRef(null);
  const beepSoundRef = useRef(null);
  const initialLoadRef = useRef(false);

  // Initialize audio context - only once
  useEffect(() => {
    const initializeAudio = async () => {
      try {
        if (window.electronAPI) window.electronAPI.initAlert();
        if (typeof AudioContext !== "undefined" || typeof webkitAudioContext !== "undefined") {
          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          audioContextRef.current = new AudioCtx();
          const sampleRate = audioContextRef.current.sampleRate;
          const duration = 0.5;
          const buffer = audioContextRef.current.createBuffer(1, sampleRate * duration, sampleRate);
          const data = buffer.getChannelData(0);
          for (let i = 0; i < data.length; i++) data[i] = Math.sin(2 * Math.PI * 800 * i / sampleRate) * 0.3;
          beepSoundRef.current = buffer;
        }
      } catch (error) {
        console.warn("Audio initialization failed:", error);
      }
    };
    initializeAudio();
    return () => {
      if (audioContextRef.current && audioContextRef.current.state !== "closed") {
        audioContextRef.current.close();
      }
    };
  }, []);

  const playAlertSound = useCallback(async () => {
    if (!audioOn) return;
    try {
      if (window.electronAPI) {
        window.electronAPI.playAlert();
        return;
      }
      if (audioContextRef.current && beepSoundRef.current) {
        if (audioContextRef.current.state === "suspended") await audioContextRef.current.resume();
        const source = audioContextRef.current.createBufferSource();
        source.buffer = beepSoundRef.current;
        source.connect(audioContextRef.current.destination);
        source.start();
      }
    } catch (error) {
      console.warn("Failed to play alert sound:", error);
    }
  }, [audioOn]);

  const stopAlertSound = useCallback(() => {
    try {
      if (window.electronAPI) window.electronAPI.stopAlert();
    } catch (error) {
      console.warn("Failed to stop alert sound:", error);
    }
  }, []);

  const addLog = useCallback((message) => {
    const now = new Date();
    const dateStr = now.toLocaleDateString('en-CA'); // YYYY-MM-DD
    const timeStr = now.toLocaleTimeString('en-GB'); // HH:MM:SS
    const timestamp = `${dateStr} ${timeStr}`;

    const logEntry = `[${timestamp}] ${message}`;
    
    setLogs((prev) => {
      // Prevent duplicate consecutive logs
      if (prev.length > 0 && prev[prev.length - 1] === logEntry) {
        return prev;
      }
      // Keep only last 99 logs
      const newLogs = [...prev, logEntry];
      return newLogs.slice(-99);
    });
}, []);


  // Load clips and status - only once on mount
  useEffect(() => {
    if (initialLoadRef.current) return;
    initialLoadRef.current = true;

    const loadInitialData = async () => {
      try {
        // Load clips
        const clipsRes = await fetch(`${API_BASE}/api/clips`);
        const clipsData = await clipsRes.json();
        setSavedClips(clipsData.map(c => c.filename) || []);
        if (clipsData && clipsData.length > 0) {
          setCurrentClip(clipsData[0].filename);
        }

        // Load status
        const statusRes = await fetch(`${API_BASE}/api/status`);
        const statusData = await statusRes.json();
        setStats(statusData.stats || {});
        setIsCameraOn(Boolean(statusData.is_camera_on));
        setIsDetecting(Boolean(statusData.is_detecting));
        if (statusData.is_detecting) {
          setDetectionStatus("detecting");
        }
        
        addLog("Initial data loaded successfully");
      } catch (err) {
        console.error("Failed to load initial data:", err);
        addLog("Failed to load initial data");
      }
    };

    loadInitialData();
  }, [addLog]); // addLog is a stable dependency due to useCallback

  // Socket.IO setup - separate from data loading
  useEffect(() => {
    socketRef.current = io(SOCKET_URL, { transports: ["websocket"] });

    socketRef.current.on("connect", () => {
      addLog("Connected to backend");
    });
    
    socketRef.current.on("disconnect", () => {
      addLog("Disconnected from backend");
    });

    socketRef.current.on("detection_update", (data) => {
      if (!data) return;
      
      if (data.stats) {
        setStats((prev) => ({ ...prev, ...data.stats }));
      }

      if (data.status === "snake_detected") {
        setDetectionStatus("snake_detected");
        setSnakePresent(true);
        playAlertSound();
        
        if (data.clip) {
          setSavedClips((prev) => {
            if (!prev.includes(data.clip)) {
              addLog(`Clip saved: ${data.clip}`);
              setCurrentClip(data.clip);
              return [data.clip, ...prev];
            }
            return prev;
          });
        }
      } else if (data.status === "no_detection" || data.status === "stopped") {
        setDetectionStatus(data.status === "stopped" ? "idle" : "detecting");
        setSnakePresent(false);
        stopAlertSound();
      }
    });

    socketRef.current.on("log", (msg) => {
      if (msg && typeof msg === 'string') {
        addLog(msg);
      }
    });

    return () => {
      if (socketRef.current) {
        socketRef.current.disconnect();
      }
    };
  }, [addLog, playAlertSound, stopAlertSound]); // Include stable callback dependencies

  const toggleCamera = async () => {
    try {
      if (!isCameraOn) {
        const response = await fetch(`${API_BASE}/api/camera/on`, { method: "POST" });
        if (!response.ok) {
          const error = await response.json();
          addLog(`Failed to turn ON camera: ${error.error}`);
          return;
        }
        setIsCameraOn(true);
        addLog("Camera turned ON");
      } else {
        const response = await fetch(`${API_BASE}/api/camera/off`, { method: "POST" });
        if (!response.ok) {
          const error = await response.json();
          addLog(`Failed to turn OFF camera: ${error.error}`);
          return;
        }
        setIsCameraOn(false);
        setIsDetecting(false);
        setDetectionStatus("idle");
        setSnakePresent(false);
        stopAlertSound();
        addLog("Camera turned OFF");
      }
    } catch (err) {
      addLog("Camera API connection failed");
      console.error(err);
    }
  };

  const startDetection = async () => {
    if (!isCameraOn) {
      addLog("Camera must be ON");
      return;
    }
    try {
      const response = await fetch(`${API_BASE}/api/start-detection`, { method: "POST" });
      if (!response.ok) {
        const error = await response.json();
        addLog(`Failed to start detection: ${error.error}`);
        return;
      }
      setIsDetecting(true);
      setDetectionStatus("detecting");
      addLog("Detection started");
    } catch (err) {
      addLog("Backend connection failed");
      console.error(err);
    }
  };

  const stopDetection = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/stop-detection`, { method: "POST" });
      if (!response.ok) {
        const error = await response.json();
        addLog(`Failed to stop detection: ${error.error}`);
        return;
      }
      setIsDetecting(false);
      setDetectionStatus("idle");
      setSnakePresent(false);
      stopAlertSound();
      addLog("Detection stopped");
    } catch (err) {
      addLog("Backend connection failed");
      console.error(err);
    }
  };

  const handleSelectClip = useCallback((clip) => {
    setCurrentClip(clip);
    addLog(`Selected clip: ${clip}`);
  }, [addLog]);

  const handleUserInteraction = useCallback(async () => {
    try {
      if (audioContextRef.current && audioContextRef.current.state === "suspended") {
        await audioContextRef.current.resume();
      }
    } catch (error) {
      console.warn("Failed to resume audio context:", error);
    }
  }, []);

  const toggleAudio = useCallback(() => {
    setAudioOn(prev => {
      const newState = !prev;
      addLog(newState ? "Alert unmuted" : "Alert muted");
      if (!newState) stopAlertSound();
      return newState;
    });
  }, [addLog, stopAlertSound]);
  // Auto-scroll logs - with throttling
  useEffect(() => {
    const timeoutId = setTimeout(() => {
      if (logsEndRef.current) {
        logsEndRef.current.scrollIntoView({ behavior: "smooth" });
      }
    }, 100);

    return () => clearTimeout(timeoutId);
  }, [logs]);

  return (
    <div className="h-screen bg-gray-900 text-white p-6 flex flex-col" onClick={handleUserInteraction}>
      {/* Header */}
      <div className="mb-6 flex-shrink-0">
        <h1 className="text-3xl font-bold mb-2 flex items-center gap-3">
          <Shield className="text-yellow-500" />
          Snake Detection System
        </h1>
        <p className="text-gray-400">Realtime detection, alerts & auto-saved clips</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 flex-grow min-h-0">
        {/* Left Panel */}
        <div className="lg:col-span-2 space-y-6">
          <div className="bg-gray-800 rounded-lg p-6">
            <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
              <Camera /> Live Feed
            </h2>

            <div className="aspect-video bg-gray-700 rounded-lg flex items-center justify-center mb-4">
              {isCameraOn ? (
                <img
                  src={`${API_BASE}/video_feed?t=${Date.now()}`}
                  alt="Live feed"
                  className="w-full h-full object-cover rounded-lg"
                  onError={() => addLog("Video feed connection lost")}
                />
              ) : (
                <div className="text-center">
                  <Eye className="w-12 h-12 mx-auto mb-2 text-gray-400" />
                  <p className="text-gray-400">Camera feed will appear here</p>
                  <p className="text-sm text-gray-500 mt-1">Turn on the camera to view feed</p>
                </div>
              )}
            </div>

            <div className={`p-4 rounded-lg mb-4 ${snakePresent ? "bg-red-600 animate-pulse" : "bg-green-600"}`}>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  {snakePresent && <AlertTriangle className="w-6 h-6 text-white animate-bounce" />}
                  <span className="font-semibold text-lg">
                    {snakePresent ? "SNAKE DETECTED!" : (detectionStatus === "detecting" ? "Monitoring..." : "Idle")}
                  </span>
                </div>
                <div className="text-right">
                  <div className="text-sm opacity-80">Session Detections</div>
                  <div className="text-xl font-bold">{stats.session_detections || 0}</div>
                </div>
              </div>
            </div>

            {/* Control Buttons */}
            <div className="flex flex-wrap gap-4">
              <button
                onClick={toggleCamera}
                className={`flex items-center gap-2 px-6 py-3 rounded-lg font-semibold transition-colors ${
                  isCameraOn ? "bg-red-600 hover:bg-red-700" : "bg-blue-600 hover:bg-blue-700"
                }`}
              >
                <Power className="w-5 h-5" />
                {isCameraOn ? "Turn OFF Camera" : "Turn ON Camera"}
              </button>

              <button
                onClick={isDetecting ? stopDetection : startDetection}
                disabled={!isCameraOn}
                className={`flex items-center gap-2 px-6 py-3 rounded-lg font-semibold transition-colors ${
                  !isCameraOn ? "bg-gray-600 cursor-not-allowed" :
                  isDetecting ? "bg-red-600 hover:bg-red-700" : "bg-green-600 hover:bg-green-700"
                }`}
              >
                {isDetecting ? <Square className="w-5 h-5" /> : <Play className="w-5 h-5" />}
                {isDetecting ? "Stop Detection" : "Start Detection"}
              </button>

              <button
                onClick={toggleAudio}
                className={`flex items-center gap-2 px-6 py-3 rounded-lg font-semibold ${
                  audioOn ? "bg-green-600 hover:bg-green-700" : "bg-gray-600 hover:bg-gray-700"
                }`}
              >
                {audioOn ? <Volume2 className="w-5 h-5" /> : <VolumeX className="w-5 h-5" />}
                {audioOn ? "Mute Alerts" : "Unmute Alerts"}
              </button>
            </div>
          </div>
        </div>

        {/* Right Panel */}
        {/* ✨ CORRECTED RIGHT PANEL ✨ */}
        {/* Right Panel */}
        <div className="flex flex-col space-y-6 min-h-0 lg:h-full">
          {/* Logs */}
          <div className="bg-gray-800 rounded-lg p-4 flex flex-col min-h-0 flex-1">
            <h2 className="text-xl font-semibold mb-2 flex-shrink-0">System Logs</h2>
            <div className="overflow-y-auto flex-1 pr-1">
              {logs.map((log, index) => (
                <div key={`${index}-${log}`} className="text-sm text-gray-200 py-1 font-mono">
                  {log}
                </div>
              ))}
              <div ref={logsEndRef} />
            </div>
          </div>

          {/* Current Clip */}
          {currentClip && (
            <div className="bg-gray-800 rounded-lg p-2 flex-none">
              <video
                key={currentClip}
                ref={savedVideoRef}
                src={`${API_BASE}/clips/${currentClip}`}
                controls
                autoPlay
                playsInline
                muted={false}
                className="w-full rounded-lg bg-black"
                style={{ minHeight: "200px" }}
                controlsList="nodownload"
                onError={(e) => {
                  const errorCode = e.target.error?.code || 0;
                  const errorMsg = getVideoErrorMessage(errorCode);
                  addLog(`Video error: ${errorMsg} for ${currentClip}`);
                }}
                onCanPlay={() => addLog(`Ready to play: ${currentClip}`)}
              />
            </div>
          )}

          {/* Saved Clips */}
          <div className="bg-gray-800 rounded-lg p-4 flex flex-col min-h-0 flex-1">
            <h2 className="text-xl font-semibold mb-2 flex-shrink-0">
              <Video /> Saved Clips ({savedClips.length})
            </h2>
            <ul className="overflow-y-auto flex-1 pr-1">
              {savedClips.length === 0 ? (
                <li className="text-gray-400 text-sm p-2">No clips saved yet</li>
              ) : (
                savedClips.map((clip, index) => (
                  <li
                    key={`${clip}-${index}`}
                    className={`flex items-center justify-between p-2 rounded cursor-pointer hover:bg-gray-700 transition-colors ${
                      clip === currentClip ? "bg-gray-700 ring-2 ring-blue-500" : ""
                    }`}
                    onClick={() => handleSelectClip(clip)}
                  >
                    <span className="truncate text-sm">{clip}</span>
                    <a
                      href={`${API_BASE}/clips/${clip}`}
                      target="_blank"
                      rel="noreferrer"
                      onClick={(e) => e.stopPropagation()}
                      className="ml-2 text-blue-400 hover:text-blue-300"
                    >
                      <Download className="w-4 h-4" />
                    </a>
                  </li>
                ))
              )}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
export default SnakeDetectionApp;