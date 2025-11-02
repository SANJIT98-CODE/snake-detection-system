const { contextBridge, ipcRenderer } = require('electron');
const { exec } = require('child_process');

contextBridge.exposeInMainWorld('electronAPI', {
  getAppVersion: () => ipcRenderer.invoke('get-app-version'),
  showSaveDialog: () => ipcRenderer.invoke('show-save-dialog'),
  showErrorDialog: (title, content) => ipcRenderer.invoke('show-error-dialog', title, content),

  // Backend ready signal
  onBackendReady: (callback) => {
    ipcRenderer.on('backend-ready', callback);
    return () => ipcRenderer.removeListener('backend-ready', callback);
  },

  initAlert: () => console.log('Alert system initialized'),
  playAlert: () => {
    if (process.platform === 'darwin') exec('afplay /System/Library/Sounds/Glass.aiff');
    else if (process.platform === 'win32') exec('powershell -c (New-Object Media.SoundPlayer "C:\\Windows\\Media\\Windows Ding.wav").PlaySync()');
    else exec('paplay /usr/share/sounds/alsa/Front_Left.wav || aplay /usr/share/sounds/alsa/Front_Left.wav || echo -e "\\a"');
  },
  stopAlert: () => console.log('Alert stopped'),

  platform: process.platform,
  openPath: (path) => require('electron').shell.openPath(path),
  openExternal: (url) => require('electron').shell.openExternal(url)
});

console.log('Preload loaded successfully');
