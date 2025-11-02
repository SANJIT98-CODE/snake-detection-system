const { app, BrowserWindow, ipcMain, shell, dialog, Menu } = require('electron');
const path = require('path');
const { spawn, exec } = require('child_process');
const fs = require('fs');
const net = require('net');

let mainWindow;
let backendProcess = null;
const BACKEND_PORT = 5001;
const isDev = process.env.NODE_ENV === 'development';
let backendReady = false;

// --- Kill old backend if port is busy ---
async function killIfPortBusy(port) {
  return new Promise((resolve) => {
    const server = net.createServer()
      .once('error', (err) => {
        if (err.code === 'EADDRINUSE') {
          console.warn(`[INFO] Port ${port} busy, killing old backend...`);
          const killCmd =
            process.platform === 'win32'
              ? `for /f "tokens=5" %a in ('netstat -ano ^| find ":${port}" ^| find "LISTENING"') do taskkill /PID %a /F`
              : `lsof -ti:${port} | xargs kill -9`;
          exec(killCmd, () => {
            console.log(`[INFO] Old backend on port ${port} killed.`);
            resolve();
          });
        } else {
          resolve();
        }
      })
      .once('listening', () => {
        server.close();
        resolve();
      })
      .listen(port);
  });
}

// --- Create Electron Window ---
function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 1200,
    minHeight: 800,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      enableRemoteModule: false,
      webSecurity: true,
    },
    icon: getIconPath(),
    show: false,
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default',
  });

  const frontendIndex = isDev
    ? path.join(__dirname, '../frontend/build/index.html')
    : path.join(process.resourcesPath, 'frontend', 'build', 'index.html');

  console.log(`[INFO] Loading frontend: ${frontendIndex}`);
  mainWindow.loadFile(frontendIndex);

  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
    if (isDev) mainWindow.webContents.openDevTools();
  });

  mainWindow.on('closed', () => (mainWindow = null));

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: 'deny' };
  });
}

// --- Get icon path ---
function getIconPath() {
  const iconName =
    process.platform === 'win32'
      ? 'icon.ico'
      : process.platform === 'darwin'
      ? 'icon.icns'
      : 'icon.png';

  const possiblePaths = [
    path.join(__dirname, 'assets', iconName),
    path.join(__dirname, '..', 'assets', iconName),
    path.join(__dirname, '../frontend/public', iconName),
  ];

  for (const iconPath of possiblePaths) {
    if (fs.existsSync(iconPath)) return iconPath;
  }
  return undefined;
}

// --- Start Backend Process ---
async function startBackendProcess() {
  await killIfPortBusy(BACKEND_PORT);

  return new Promise((resolve, reject) => {
    const backendRootDir = isDev
      ? path.join(__dirname, '..', 'backend')
      : path.join(process.resourcesPath, 'backend');

    const executablePath = isDev
      ? path.join(backendRootDir, 'app.py')
      : path.join(backendRootDir, 'dist', 'app');

    const spawnCmd = isDev ? ['python3', executablePath] : [executablePath];

    console.log(`[INFO] Starting backend from: ${spawnCmd[0]} in ${backendRootDir}`);

    backendProcess = spawn(spawnCmd[0], spawnCmd.slice(1), {
      cwd: backendRootDir,
      stdio: 'pipe',
    });

    backendProcess.stdout.on('data', (data) => {
      const str = data.toString();
      console.log(`[Backend stdout]: ${str}`);
      if (str.includes(`http://127.0.0.1:${BACKEND_PORT}`)) {
        backendReady = true;
        console.log('[INFO] Backend started successfully.');
        resolve();
      }
    });

    backendProcess.stderr.on('data', (data) => {
      console.error(`[Backend stderr]: ${data}`);
    });

    backendProcess.on('error', (err) => {
      console.error('[ERROR] Backend failed to start:', err);
      reject(err);
    });

    backendProcess.on('exit', (code) => {
      backendReady = false;
      console.log(`[INFO] Backend exited with code ${code}`);
    });

    setTimeout(() => {
      backendReady = true;
      resolve();
    }, 10000);
  });
}

// --- Stop Backend Process ---
function stopBackendProcess() {
  if (backendProcess && !backendProcess.killed) {
    console.log('[INFO] Stopping backend process...');
    try {
      if (process.platform === 'win32') {
        spawn('taskkill', ['/pid', backendProcess.pid, '/f', '/t']);
      } else {
        process.kill(backendProcess.pid, 'SIGTERM');
      }
    } catch (e) {
      console.warn('[WARN] Graceful kill failed, forcing SIGKILL:', e);
      try {
        process.kill(backendProcess.pid, 'SIGKILL');
      } catch (err) {
        console.error('[ERROR] Force kill also failed:', err);
      }
    }
  }
}

// --- App Menu ---
function createApplicationMenu() {
  const template = [
    {
      label: 'File',
      submenu: [
        {
          label: 'Quit',
          accelerator: process.platform === 'darwin' ? 'Cmd+Q' : 'Ctrl+Q',
          click: () => app.quit(),
        },
      ],
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forceReload' },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    { label: 'Window', submenu: [{ role: 'minimize' }, { role: 'close' }] },
    {
      label: 'Help',
      submenu: [
        {
          label: 'About Snake Detection System',
          click: () =>
            dialog.showMessageBox(mainWindow, {
              type: 'info',
              title: 'About',
              message: 'Snake Detection System v1.0.0',
              detail:
                'Real-time snake detection with AI-powered alerts and automatic video recording.',
            }),
        },
      ],
    },
  ];

  if (process.platform === 'darwin') {
    template.unshift({
      label: app.getName(),
      submenu: [
        { role: 'about' },
        { type: 'separator' },
        { role: 'services' },
        { type: 'separator' },
        { role: 'hide' },
        { role: 'hideOthers' },
        { role: 'unhide' },
        { type: 'separator' },
        { role: 'quit' },
      ],
    });
  }

  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

// --- App Events ---
app.whenReady().then(async () => {
  try {
    console.log('[INFO] App ready — starting backend...');
    await startBackendProcess();
    console.log('[INFO] Backend started successfully.');

    createWindow();
    createApplicationMenu();
  } catch (err) {
    console.error('[ERROR] Failed to start app:', err);
    dialog.showErrorBox(
      'Startup Error',
      `Failed to start backend server:\n\n${err.message}`
    );
    app.quit();
  }
});

// --- macOS reopen handler (fix backend missing on reopen) ---
app.on('activate', async () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    if (!backendReady) {
      console.log('[INFO] Backend not running — restarting...');
      await startBackendProcess();
    }
    createWindow();
  }
});

app.on('before-quit', (event) => {
  if (backendProcess && !backendProcess.killed) {
    console.log('[INFO] Quitting app, stopping backend...');
    event.preventDefault();
    stopBackendProcess();
    setTimeout(() => app.exit(0), 1500);
  }
});

app.on('window-all-closed', () => {
  stopBackendProcess();
  if (process.platform !== 'darwin') app.quit();
});

console.log('[INFO] Electron main process initialized.');
