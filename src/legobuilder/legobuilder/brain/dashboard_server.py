"""Standalone FastAPI dashboard server for monitoring the build workflow.

Runs outside the ROS graph (no ROS dependencies).  The brain node
pushes events via HTTP POST; browsers consume them via Server-Sent
Events (SSE).

Usage::

    .venv/bin/python -m legobuilder.brain.dashboard_server
    # or
    .venv/bin/uvicorn legobuilder.brain.dashboard_server:app \
        --host 0.0.0.0 --port 8001
"""

import asyncio
import json
import signal
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse


_clients: list[asyncio.Queue] = []
_recent_events: deque = deque(maxlen=200)
_shutdown_event: asyncio.Event = asyncio.Event()


def _notify_shutdown():
    """Signal all SSE generators to exit."""
    _shutdown_event.set()
    for q in _clients:
        try:
            q.put_nowait(None)
        except asyncio.QueueFull:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and tear down server state."""
    _clients.clear()
    _recent_events.clear()
    _shutdown_event.clear()

    # Install signal handlers so SSE connections drop before uvicorn
    # tries to drain them (avoids the shutdown deadlock).
    loop = asyncio.get_running_loop()
    original_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        original_handlers[sig] = loop._default_executor  # save ref
        try:
            original = signal.getsignal(sig)
            original_handlers[sig] = original

            def _handler(signum, frame, _orig=original):
                _notify_shutdown()
                # Re-raise to uvicorn so it proceeds with shutdown
                if callable(_orig) and _orig not in (signal.SIG_DFL, signal.SIG_IGN):
                    _orig(signum, frame)
                else:
                    raise KeyboardInterrupt

            signal.signal(sig, _handler)
        except (OSError, ValueError):
            pass  # not main thread, skip

    print("Dashboard server ready")
    yield
    _notify_shutdown()
    _clients.clear()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ready": True}


@app.post("/events")
async def receive_event(request: Request):
    """Receive an event from the brain node and fan out to SSE clients."""
    event = await request.json()
    _recent_events.append(event)
    for q in _clients:
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass
    return {"ok": True}


@app.get("/snapshot")
def snapshot():
    """Return recent events for late-joining browsers."""
    return JSONResponse(content=list(_recent_events))


@app.get("/events/stream")
async def event_stream(request: Request):
    """SSE endpoint: streams events to connected browsers."""
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    _clients.append(q)

    async def generate():
        try:
            while not _shutdown_event.is_set():
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15)
                    if event is None:
                        break  # Shutdown sentinel
                    yield f"data: {json.dumps(event, default=str)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if q in _clients:
                _clients.remove(q)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the dashboard HTML page."""
    return _DASHBOARD_HTML


_DASHBOARD_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Block Builder Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
    background: #0d1117; color: #c9d1d9;
    padding: 16px; line-height: 1.5;
  }
  h1 { font-size: 1.2rem; margin-bottom: 12px; }
  .header {
    display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #30363d; padding-bottom: 8px; margin-bottom: 16px;
  }
  .status-dot {
    width: 10px; height: 10px; border-radius: 50%;
    display: inline-block; margin-right: 6px;
  }
  .online { background: #3fb950; }
  .offline { background: #f85149; }
  .unknown { background: #8b949e; }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 16px;
  }
  .card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 6px; padding: 12px;
  }
  .card h2 {
    font-size: 0.85rem; color: #8b949e;
    text-transform: uppercase; letter-spacing: 0.05em;
    margin-bottom: 8px;
  }
  .card.full { grid-column: 1 / -1; }
  .phase-badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-weight: bold; font-size: 0.85rem;
    background: #1f6feb; color: #fff;
  }
  .phase-idle { background: #30363d; color: #8b949e; }
  .phase-grasp { background: #da3633; }
  .phase-approach { background: #d29922; color: #000; }
  .phase-place { background: #3fb950; color: #000; }
  .phase-scan { background: #a371f7; }
  .phase-grip_check { background: #f778ba; }
  .phase-grip_connection_detection { background: #f0883e; color: #000; }
  .phase-clearing_drop { background: #8b949e; }
  .phase-connection_drop { background: #8b949e; }
  .kv { margin: 4px 0; }
  .kv .label { color: #8b949e; font-size: 0.8rem; }
  .kv .value { color: #e6edf3; }
  .health-row {
    display: flex; gap: 24px; flex-wrap: wrap;
  }
  .health-item { display: flex; align-items: center; gap: 6px; }
  #event-log {
    max-height: 300px; overflow-y: auto;
    font-size: 0.78rem; line-height: 1.6;
  }
  .log-entry { border-bottom: 1px solid #21262d; padding: 2px 0; }
  .log-time { color: #8b949e; }
  .log-source { color: #58a6ff; }
  .log-type { color: #d2a8ff; }
  #three-canvas {
    width: 100%; height: 350px;
    border-radius: 4px;
    cursor: grab;
  }
  #three-canvas:active { cursor: grabbing; }
  .structure-stats {
    margin-top: 8px; font-size: 0.8rem; color: #8b949e;
  }
</style>
</head>
<body>
<div class="header">
  <h1>Block Builder Dashboard</h1>
  <div id="conn-status">
    <span class="status-dot unknown"></span> connecting...
  </div>
</div>

<div class="grid">
  <div class="card full">
    <h2>Block Structure</h2>
    <canvas id="three-canvas"></canvas>
    <div class="structure-stats">
      <span id="struct-info">Waiting for structure data...</span>
    </div>
  </div>

  <div class="card full">
    <h2>Build Pipeline</h2>
    <div class="kv">
      <span class="label">Phase: </span>
      <span id="pipeline-phase" class="phase-badge phase-idle">IDLE</span>
    </div>
    <div class="kv">
      <span class="label">Target Cell: </span>
      <span id="pipeline-target" class="value">--</span>
    </div>
    <div class="kv">
      <span class="label">Block Type: </span>
      <span id="pipeline-block" class="value">--</span>
    </div>
    <div class="kv">
      <span class="label">Detail: </span>
      <span id="pipeline-detail" class="value">--</span>
    </div>
  </div>

  <div class="card">
    <h2>Structure Scanner</h2>
    <div class="kv">
      <span class="label">State: </span>
      <span id="scanner-state" class="phase-badge phase-idle">IDLE</span>
    </div>
    <div class="kv">
      <span class="label">Last Scan: </span>
      <span id="scanner-result" class="value">--</span>
    </div>
  </div>

  <div class="card">
    <h2>Calibrator</h2>
    <div class="kv">
      <span class="label">State: </span>
      <span id="calibrator-state" class="phase-badge phase-idle">IDLE</span>
    </div>
  </div>

  <div class="card full">
    <h2>Node Health</h2>
    <div class="health-row">
      <div class="health-item">
        <span id="health-manipulator" class="status-dot unknown"></span>
        Manipulator
      </div>
      <div class="health-item">
        <span id="health-detector" class="status-dot unknown"></span>
        Detector
      </div>
      <div class="health-item">
        <span id="health-ik_solver" class="status-dot unknown"></span>
        IK Solver
      </div>
    </div>
  </div>

  <div class="card full">
    <h2>Event Log</h2>
    <div id="event-log"></div>
  </div>
</div>

<script>
const MAX_LOG = 100;
const BLOCK_COLORS = {
  1: 0xffff00,  // YELLOW
  2: 0x0000ff,  // BLUE
  3: 0x00ff00,  // GREEN
  4: 0xff0000,  // RED
};

// ── Three.js scene setup ──────────────────────────────────────────
const canvas = document.getElementById('three-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setClearColor(0x1a1e24);
renderer.setPixelRatio(window.devicePixelRatio);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 2, 0.1, 100);
camera.position.set(8, 6, 8);
camera.lookAt(0, 0, 0);

scene.add(new THREE.AmbientLight(0xffffff, 0.6));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
dirLight.position.set(5, 10, 7);
scene.add(dirLight);

// Inline OrbitControls (minimal)
let orbiting = false, orbitStart = {x:0, y:0};
let spherical = {theta: Math.PI/4, phi: Math.PI/4, r: 12};

function updateCamera() {
  const st = Math.sin(spherical.phi);
  camera.position.set(
    spherical.r * st * Math.sin(spherical.theta) + orbitCenter.x,
    spherical.r * Math.cos(spherical.phi) + orbitCenter.y,
    spherical.r * st * Math.cos(spherical.theta) + orbitCenter.z
  );
  camera.lookAt(orbitCenter);
}
let orbitCenter = new THREE.Vector3(0, 0, 0);

canvas.addEventListener('mousedown', e => { orbiting = true; orbitStart = {x: e.clientX, y: e.clientY}; });
canvas.addEventListener('mousemove', e => {
  if (!orbiting) return;
  spherical.theta -= (e.clientX - orbitStart.x) * 0.008;
  spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1,
    spherical.phi + (e.clientY - orbitStart.y) * 0.008));
  orbitStart = {x: e.clientX, y: e.clientY};
  updateCamera();
});
canvas.addEventListener('mouseup', () => { orbiting = false; });
canvas.addEventListener('mouseleave', () => { orbiting = false; });
canvas.addEventListener('wheel', e => {
  spherical.r = Math.max(3, Math.min(30, spherical.r + e.deltaY * 0.01));
  updateCamera();
  e.preventDefault();
}, {passive: false});
// Touch support
canvas.addEventListener('touchstart', e => {
  if (e.touches.length === 1) {
    orbiting = true;
    orbitStart = {x: e.touches[0].clientX, y: e.touches[0].clientY};
  }
});
canvas.addEventListener('touchmove', e => {
  if (!orbiting || e.touches.length !== 1) return;
  const t = e.touches[0];
  spherical.theta -= (t.clientX - orbitStart.x) * 0.008;
  spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1,
    spherical.phi + (t.clientY - orbitStart.y) * 0.008));
  orbitStart = {x: t.clientX, y: t.clientY};
  updateCamera();
  e.preventDefault();
}, {passive: false});
canvas.addEventListener('touchend', () => { orbiting = false; });

// ── Structure state ───────────────────────────────────────────────
let blockGrid = null;
let placedGrid = null;
const targetGroup = new THREE.Group();
const placedGroup = new THREE.Group();
scene.add(targetGroup);
scene.add(placedGroup);

const boxGeo = new THREE.BoxGeometry(0.9, 0.9, 0.9);
const edgeGeo = new THREE.EdgesGeometry(boxGeo);

function buildScene(block_grid, placed_grid) {
  blockGrid = block_grid;
  placedGrid = placed_grid;

  // Clear existing
  while (targetGroup.children.length) targetGroup.remove(targetGroup.children[0]);
  while (placedGroup.children.length) placedGroup.remove(placedGroup.children[0]);

  const rows = block_grid.length;
  const cols = block_grid[0].length;
  const layers = block_grid[0][0].length;

  // Center the structure
  orbitCenter.set(cols / 2, layers / 2, rows / 2);

  let totalBlocks = 0;
  let placedCount = 0;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      for (let l = 0; l < layers; l++) {
        const val = block_grid[r][c][l];
        if (val === 0) continue;
        totalBlocks++;

        const color = BLOCK_COLORS[val] || 0xcccccc;
        const pVal = placed_grid[r][c][l];

        if (pVal !== 0) {
          // Placed: solid cube
          placedCount++;
          const mat = new THREE.MeshLambertMaterial({
            color: color, transparent: true, opacity: 0.9
          });
          const mesh = new THREE.Mesh(boxGeo, mat);
          mesh.position.set(c, l, r);
          placedGroup.add(mesh);

          // Dark edge outline
          const line = new THREE.LineSegments(edgeGeo,
            new THREE.LineBasicMaterial({ color: 0x333333 }));
          line.position.copy(mesh.position);
          placedGroup.add(line);
        } else {
          // Target (unplaced): wireframe
          const line = new THREE.LineSegments(edgeGeo,
            new THREE.LineBasicMaterial({ color: color, transparent: true, opacity: 0.3 }));
          line.position.set(c, l, r);
          targetGroup.add(line);
        }
      }
    }
  }

  updateCamera();
  document.getElementById('struct-info').textContent =
    placedCount + ' / ' + totalBlocks + ' blocks placed (' +
    rows + 'x' + cols + 'x' + layers + ' grid)';
}

function updatePlaced(placed_grid) {
  if (!blockGrid) return;
  buildScene(blockGrid, placed_grid);
}

// Resize handler
function resizeRenderer() {
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resizeRenderer);

// Render loop
function animate() {
  requestAnimationFrame(animate);
  renderer.render(scene, camera);
}
resizeRenderer();
updateCamera();
animate();

// ── Event handling ────────────────────────────────────────────────
function fmt(t) {
  return typeof t === 'number' ? t.toFixed(1) + 's' : '--';
}

function handleEvent(ev) {
  // Structure events
  if (ev.type === 'structure') {
    buildScene(ev.data.block_grid, ev.data.placed_grid);
    return;
  }
  if (ev.type === 'structure_update') {
    updatePlaced(ev.data.placed_grid);
    return;
  }

  // State change events
  if (ev.type === 'state_change') {
    if (ev.source === 'pipeline') {
      const phase = ev.data.phase || 'idle';
      const el = document.getElementById('pipeline-phase');
      el.textContent = phase.toUpperCase();
      el.className = 'phase-badge phase-' + (phase || 'idle');
      document.getElementById('pipeline-target').textContent =
        ev.data.target_cell || '--';
      document.getElementById('pipeline-block').textContent =
        ev.data.block_type || '--';
      document.getElementById('pipeline-detail').textContent =
        ev.data.detail || '--';
    } else if (ev.source === 'scanner') {
      const el = document.getElementById('scanner-state');
      el.textContent = (ev.data.state || 'idle').toUpperCase();
      el.className = 'phase-badge phase-' + (ev.data.state === 'idle' ? 'idle' : 'scan');
    } else if (ev.source === 'calibrator') {
      const el = document.getElementById('calibrator-state');
      el.textContent = (ev.data.state || 'idle').toUpperCase();
      el.className = 'phase-badge phase-' + (ev.data.state === 'idle' ? 'idle' : 'scan');
    }
  } else if (ev.type === 'health') {
    for (const [node, online] of Object.entries(ev.data)) {
      const dot = document.getElementById('health-' + node);
      if (dot) dot.className = 'status-dot ' + (online ? 'online' : 'offline');
    }
  } else if (ev.type === 'scan_result') {
    document.getElementById('scanner-result').textContent =
      (ev.data.placed_count || 0) + ' placed, ' +
      (ev.data.unassigned_count || 0) + ' unassigned, target=' +
      (ev.data.target_cell || '--');
  } else if (ev.type === 'detection') {
    document.getElementById('pipeline-detail').textContent =
      'grip: ' + (ev.data.grip_quality || '?') +
      ' (diag=' + (ev.data.diagonal_score || 0).toFixed(2) +
      ', h=' + (ev.data.height_score || 0).toFixed(1) + ')';
  }

  // Add to event log (skip structure/structure_update — too verbose)
  if (ev.type === 'structure' || ev.type === 'structure_update') return;
  const log = document.getElementById('event-log');
  const entry = document.createElement('div');
  entry.className = 'log-entry';
  entry.innerHTML =
    '<span class="log-time">' + fmt(ev.timestamp) + '</span> ' +
    '<span class="log-source">[' + (ev.source || '?') + ']</span> ' +
    '<span class="log-type">' + (ev.type || '?') + '</span> ' +
    JSON.stringify(ev.data || {});
  log.insertBefore(entry, log.firstChild);
  while (log.children.length > MAX_LOG) log.removeChild(log.lastChild);
}

// Hydrate from snapshot
fetch('/snapshot')
  .then(r => r.json())
  .then(events => events.forEach(handleEvent))
  .catch(() => {});

// SSE connection
function connect() {
  const es = new EventSource('/events/stream');
  const statusEl = document.getElementById('conn-status');

  es.onopen = () => {
    statusEl.innerHTML = '<span class="status-dot online"></span> connected';
  };
  es.onmessage = (msg) => {
    try { handleEvent(JSON.parse(msg.data)); } catch(e) {}
  };
  es.onerror = () => {
    statusEl.innerHTML = '<span class="status-dot offline"></span> disconnected';
    es.close();
    setTimeout(connect, 2000);
  };
}
connect();
</script>
</body>
</html>
"""


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
