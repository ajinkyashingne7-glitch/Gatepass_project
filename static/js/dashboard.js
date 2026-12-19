const statusEndpoint = "/api/latest-status";
const detectorStatusEndpoint = "/api/detector-status";
const detectorControlEndpoint = "/api/detector-control";
const deniedAudioCooldown = 8000;
let lastDeniedTime = 0;

function playDeniedAlert() {
  if (!window.AudioContext) {
    return;
  }

  const now = Date.now();
  if (now - lastDeniedTime < deniedAudioCooldown) {
    return;
  }

  lastDeniedTime = now;
  const audioCtx = new AudioContext();
  const oscillator = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  oscillator.type = "sine";
  oscillator.frequency.value = 560;
  gain.gain.setValueAtTime(0.1, audioCtx.currentTime);
  oscillator.connect(gain);
  gain.connect(audioCtx.destination);
  oscillator.start();
  oscillator.stop(audioCtx.currentTime + 0.24);
}

function playGrantedTone() {
  if (!window.AudioContext) return;
  const audioCtx = new AudioContext();
  const oscillator = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  oscillator.type = "sine";
  oscillator.frequency.value = 880;
  gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
  oscillator.connect(gain);
  gain.connect(audioCtx.destination);
  oscillator.start();
  oscillator.stop(audioCtx.currentTime + 0.18);
}

function updateStatusCards(status) {
  const fields = {
    vehicle_number: "statusPlate",
    owner_name: "statusOwner",
    vehicle_type: "statusType",
    status: "statusState",
    message: "statusMessage",
    timestamp: "statusTimestamp",
  };

  Object.keys(fields).forEach((key) => {
    const element = document.getElementById(fields[key]);
    if (element && status[key] !== undefined) {
      element.textContent = status[key] || "-";
    }
  });

  if (status.status === "DENIED") {
    playDeniedAlert();
    const st = document.getElementById('statusState');
    if (st) st.className = 'text-danger';
  } else if (status.status === 'GRANTED') {
    playGrantedTone();
    const st = document.getElementById('statusState');
    if (st) st.className = 'text-success';
  }

  if (status.running !== undefined) {
    setDetectorUIState(status.running);
  }
}

function setDetectorUIState(running) {
  const btn = document.getElementById('detectorToggleBtn');
  const badge = document.getElementById('detectorStateBadge');
  const cameraBadge = document.getElementById('cameraStatusBadge');
  if (btn) {
    if (running) {
      btn.textContent = 'Stop Detector';
      btn.className = 'btn btn-danger btn-sm';
    } else {
      btn.textContent = 'Start Detector';
      btn.className = 'btn btn-success btn-sm';
    }
  }
  if (badge) {
    badge.textContent = running ? 'Running' : 'Stopped';
    badge.className = running ? 'badge bg-success' : 'badge bg-secondary';
  }
  if (cameraBadge) {
    cameraBadge.textContent = running ? 'Running' : 'Stopped';
    cameraBadge.className = running ? 'badge bg-success' : 'badge bg-secondary';
  }
}

async function controlDetector(action) {
  try {
    const res = await fetch(detectorControlEndpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    });
    if (!res.ok) {
      return null;
    }
    return await res.json();
  } catch (e) {
    return null;
  }
}

async function refreshDashboardStatus() {
  try {
    const response = await fetch(statusEndpoint);
    if (!response.ok) {
      throw new Error("Failed to load status");
    }
    const status = await response.json();
    updateStatusCards(status);
  } catch (error) {
    console.warn(error);
  }
}

window.addEventListener("load", () => {
  refreshDashboardStatus();
  setInterval(refreshDashboardStatus, 2200);
});

// scan toggle handling
async function getScanStatus() {
  try {
    const res = await fetch('/api/scan-status');
    if (!res.ok) return false;
    const j = await res.json();
    return !!j.scan_registered_only;
  } catch (e) {
    return false;
  }
}

async function toggleScan() {
  try {
    const res = await fetch('/api/toggle-scan', { method: 'POST' });
    if (!res.ok) return null;
    return await res.json();
  } catch (e) {
    return null;
  }
}

window.addEventListener('load', async () => {
  const cb = document.getElementById('scanToggle');
  if (cb) {
    const state = await getScanStatus();
    cb.checked = state;
    cb.addEventListener('change', async () => {
      const result = await toggleScan();
      if (result && result.scan_registered_only !== undefined) {
        cb.checked = result.scan_registered_only;
      }
    });
  }

  const btn = document.getElementById('detectorToggleBtn');
  if (btn) {
    btn.addEventListener('click', async () => {
      const currentText = btn.textContent || '';
      const action = currentText.includes('Stop') ? 'stop' : 'start';
      const result = await controlDetector(action);
      if (result && result.running !== undefined) {
        setDetectorUIState(result.running);
      }
    });
  }
});
