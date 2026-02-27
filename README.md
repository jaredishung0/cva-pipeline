# CVA — CAD Vectorization Agent

## Complete System Architecture v2.0

-----

## 1. The Problem

A raster image of a construction drawing needs to become an editable, dimensionally accurate DXF file. The extraction must be verifiable, precise to ±0.3 feet in real-world units, and the final output must be usable in QCAD — not just technically valid DXF, but professionally structured with proper layers, blocks, and entity types that a landscape architect would recognize as production-quality work.

The hard part is not file conversion. The hard part is *seeing* what’s in the drawing and *understanding* it the way a trained draftsperson does — distinguishing a building footprint from a pool edge, recognizing that parking stalls are parallel and equally spaced, knowing that a lazy river maintains constant channel width, and extracting all of this as precise coordinates from a sea of pixels.

-----

## 2. Core Insight: Coordinate-Aware Vision

MLLMs fail at precise extraction because they look at pixels without a reference frame. A human tracing in QCAD has a cursor reporting coordinates, snap indicators, and the ability to zoom to 1600% on a corner. CVA gives the agent the same capability through a **multi-scale grid overlay system** — the foundational infrastructure everything else builds on.

### 2.1 Grid Overlay Levels

**Level 0 — Full Sheet Survey**

- Full resolution image (e.g. 4000×2500 px)
- Cyan grid lines at 100px intervals
- Coordinate labels every 500px
- Purpose: semantic inventory, element discovery, rough localization

**Level 1 — Tile Extraction**

- 800×800px tiles with 100px overlap on all edges
- 25px grid intervals, labels map to global pixel frame
- Named by grid position (A1, B2, C3…)
- Purpose: element tracing, point identification

**Level 2 — Detail Verification**

- 200×200px crops centered on features of interest
- 10px grid, individual pixels visible
- Purpose: corner placement, tangent points, curve inflections, sub-pixel accuracy (±2-3px)

### 2.2 Grid Implementation

```python
def create_gridded_view(source_image, origin, size, grid_spacing, label_every):
    """
    Generate a viewport with baked-in coordinate reference.
    
    Args:
        source_image: full-resolution source (numpy array)
        origin: (x, y) global pixel coords of viewport top-left
        size: (w, h) of crop in pixels
        grid_spacing: pixels between grid lines
        label_every: label every N grid lines
    
    Returns:
        numpy array with grid overlay, coordinates in global frame
    """
    crop = source_image[origin[1]:origin[1]+size[1], 
                        origin[0]:origin[0]+size[0]].copy()
    
    for x in range(0, size[0], grid_spacing):
        cv2.line(crop, (x, 0), (x, size[1]), (255, 255, 0), 1)
        if x % (grid_spacing * label_every) == 0:
            global_x = origin[0] + x
            cv2.putText(crop, str(global_x), (x+2, 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
    
    for y in range(0, size[1], grid_spacing):
        cv2.line(crop, (0, y), (size[0], y), (255, 255, 0), 1)
        if y % (grid_spacing * label_every) == 0:
            global_y = origin[1] + y
            cv2.putText(crop, str(global_y), (2, y+12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
    
    return crop
```

-----

## 3. Dual CAD Engine Architecture

### 3.1 Design Rationale

**v2.0 change**: CVA uses two CAD interfaces — **ezdxf** for autonomous extraction and **QCAD** for collaborative editing — selected by pipeline phase, not agent choice. This is an infrastructure decision, not an intelligence decision.

The two modes serve fundamentally different cognitive processes:

**ezdxf = the agent thinking in code.** During extraction, the agent is deep in a computational loop — fitting rectangles, validating coordinates, running DuckDB queries. Generating Python that calls ezdxf is native to that thought process. No external process, no TCP round-trip, no “is QCAD running?” checks. The agent writes code, executes it, gets a DXF, inspects it programmatically. Zero dependencies, zero infrastructure risk.

**QCAD = the shared workspace.** When the drawing is ready for human eyes, when collaborative editing starts, when the agent monitors the human’s work — QCAD is the interface. The GUI, the live state, the screenshots, the bidirectional monitoring. The human never touches ezdxf; the agent never uses QCAD for bulk geometry generation.

### 3.2 Phase-Based Engine Selection

```
Phase 1-4: EXTRACTION & VALIDATION
  Engine: ezdxf + DuckDB
  Mode: Pure Python, zero external dependencies
  Characteristics:
    - Fast iteration loops (sub-second write-validate cycles)
    - Programmatic inspection of DXF entities
    - DXF is a working artifact, not a deliverable
    - Pipeline runs without GUI, display, or QCAD installation
    - Agent generates Python code → ezdxf → DXF file
  
  ↓ (stage gate: all validation rules pass)
  
Phase 5: QCAD SYNC
  Engine: QCAD Bridge
  Mode: One-time load of validated DXF into running QCAD
  Characteristics:
    - QCAD becomes source of truth from this point
    - Agent confirms visual fidelity via viewport capture
    - Human sees the drawing for the first time
  
  ↓
  
Phase 6: COLLABORATIVE EDITING
  Engine: QCAD Bridge (bidirectional)
  Mode: Agent monitors via bridge, human works in QCAD GUI
  Characteristics:
    - Agent validates human edits in real-time
    - Agent can push corrections through bridge API
    - All changes visible to both parties simultaneously
  
  ↓ (optional loop-back)
  
Phase 6b: AGENT CORRECTIONS IN QCAD
  Engine: QCAD Bridge (agent → QCAD)
  Mode: If validation fails during human editing,
        agent pushes fixes directly into live session
  Characteristics:
    - Uses QCAD Simple API via bridge (not ezdxf)
    - Human sees corrections appear in real-time
    - Agent explains corrections via reasoning chain
```

### 3.3 CADWriter Abstraction

A thin unified interface so extraction code doesn’t couple to ezdxf internals. This also provides the future option to route writes through QCAD if needed, though the default path during extraction is always ezdxf.

```python
import ezdxf
from pathlib import Path

class CADWriter:
    """
    Unified CAD write interface.
    
    Primary backend: ezdxf (Phases 1-4, autonomous extraction)
    Secondary backend: QCAD bridge (Phase 6b, live corrections)
    
    The agent calls CADWriter methods during extraction.
    It's all ezdxf underneath — fast, in-process, no dependencies.
    When it's time to hand off, push_to_qcad() opens the file
    in the running QCAD instance through the bridge.
    """
    
    def __init__(self, dxf_version="R2018"):
        self.doc = ezdxf.new(dxfversion=dxf_version)
        self.msp = self.doc.modelspace()
        self._qcad_bridge = None  # lazy-initialized
    
    def ensure_layer(self, name, color=7, linetype="CONTINUOUS"):
        if name not in self.doc.layers:
            self.doc.layers.add(name, color=color, linetype=linetype)
    
    def add_polyline(self, points, layer, closed=True):
        self.ensure_layer(layer)
        self.msp.add_lwpolyline(
            points, close=closed,
            dxfattribs={'layer': layer}
        )
    
    def add_line(self, start, end, layer):
        self.ensure_layer(layer)
        self.msp.add_line(start, end, dxfattribs={'layer': layer})
    
    def add_arc(self, center, radius, start_angle, end_angle, layer):
        self.ensure_layer(layer)
        self.msp.add_arc(
            center=center, radius=radius,
            start_angle=start_angle, end_angle=end_angle,
            dxfattribs={'layer': layer}
        )
    
    def add_circle(self, center, radius, layer):
        self.ensure_layer(layer)
        self.msp.add_circle(center=center, radius=radius,
                           dxfattribs={'layer': layer})
    
    def add_block_insert(self, block_name, position, layer, 
                         x_scale=1.0, y_scale=1.0, rotation=0.0):
        self.ensure_layer(layer)
        self.msp.add_blockref(
            block_name, position,
            dxfattribs={
                'layer': layer,
                'xscale': x_scale,
                'yscale': y_scale,
                'rotation': rotation
            }
        )
    
    def add_text(self, text, position, height, layer, rotation=0.0):
        self.ensure_layer(layer)
        self.msp.add_text(
            text, height=height, rotation=rotation,
            dxfattribs={'layer': layer}
        ).set_placement(position)
    
    def save(self, path):
        """Flush to DXF file. Used during extraction (Phases 1-4)."""
        self.doc.saveas(str(path))
    
    def push_to_qcad(self, bridge=None):
        """
        Load current DXF into running QCAD via bridge.
        Called at Phase 5 stage gate.
        """
        if bridge:
            self._qcad_bridge = bridge
        if not self._qcad_bridge:
            raise RuntimeError("QCAD bridge not connected")
        
        # Save to temp, then tell QCAD to open it
        tmp_path = Path("working/staging.dxf")
        self.save(tmp_path)
        self._qcad_bridge.execute(
            f'di.importFile("{tmp_path.resolve()}")'
        )
```

### 3.4 Graceful Degradation

When QCAD is not running — batch processing, headless servers, testing extraction logic, CI pipelines — the entire extraction pipeline (Phases 1-4) works end-to-end. ezdxf produces valid DXF files that can be opened in QCAD later. The pipeline never *requires* the full stack to be running simultaneously.

This also means Claude Code hooks (PreCompact, SessionEnd) work without QCAD. The handover snapshots DuckDB + ezdxf output without needing a running GUI process.

-----

## 4. QCAD Bridge Architecture

### 4.1 Overview

The QCAD bridge provides a bidirectional communication channel between the agent (Claude Code / Python) and the running QCAD application. It consists of three layers:

```
┌──────────────────────────────────────────────────────────┐
│  QCAD Process (GUI running on human's desktop)            │
│  ┌──────────────────────────────────────────────────────┐ │
│  │  cva-bridge.js  (ECMAScript add-on, loaded at start) │ │
│  │  ┌────────────────┐  ┌─────────────────────────────┐ │ │
│  │  │ QTcpServer      │  │ State Monitor               │ │ │
│  │  │ localhost:23405 │  │ - RDocument change listener  │ │ │
│  │  │ JSON-RPC in/out │  │ - selection change listener  │ │ │
│  │  │                 │  │ - viewport bounds tracker    │ │ │
│  │  │ Commands:       │  │ - entity add/modify/delete   │ │ │
│  │  │  execute(js)    │  │ - layer state changes        │ │ │
│  │  │  query(filter)  │  │ - save/load events           │ │ │
│  │  │  capture(opts)  │  │                              │ │ │
│  │  │  state()        │  │ Pushes events to all clients │ │ │
│  │  └───────┬────────┘  └──────────────┬──────────────┘ │ │
│  │          └──────────────────────────┘                 │ │
│  └───────────────────────────────────────────────────────┘ │
│  RDocument ←→ DXF file (live, human sees everything)      │
└────────────────────────┬──────────────────────────────────┘
                         │ TCP localhost:23405
                         │ JSON-RPC over newline-delimited JSON
                         │
┌────────────────────────┴──────────────────────────────────┐
│  cva-qcad-mcp (Python process, runs alongside Claude Code)│
│  ┌────────────────┐  ┌─────────────────────────────┐      │
│  │ TCP Client      │  │ State Cache                 │      │
│  │ to QCAD :23405  │  │ - mirrors entity list       │      │
│  │                 │  │ - mirrors layer states      │      │
│  │ Reconnects      │  │ - mirrors viewport bounds   │      │
│  │ automatically   │  │ - event log (file-backed)   │      │
│  └───────┬────────┘  └──────────────┬──────────────┘      │
│          │                          │                      │
│  ┌───────┴──────────────────────────┴──────────────┐      │
│  │ MCP Server (stdio transport)                     │      │
│  │                                                  │      │
│  │ Tools (5 primitives):                            │      │
│  │  qcad_execute   — run JS code in QCAD context    │      │
│  │  qcad_state     — get drawing state snapshot     │      │
│  │  qcad_entities  — query entities by filter       │      │
│  │  qcad_capture   — screenshot viewport to PNG     │      │
│  │  qcad_events    — get recent change events       │      │
│  │                                                  │      │
│  │ All tool outputs → saved to file for context     │      │
│  │ preservation (never consume context window)      │      │
│  └──────────────────────────────────────────────────┘      │
└────────────────────────┬──────────────────────────────────┘
                         │ MCP (stdio)
                         │
┌────────────────────────┴──────────────────────────────────┐
│  Claude Code                                               │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ .claude/skills/qcad-bridge/SKILL.md                  │  │
│  │                                                      │  │
│  │ Teaches the agent:                                   │  │
│  │  - How to compose 5 MCP primitives into operations   │  │
│  │  - QCAD Simple API patterns (addLine, addPolyline)   │  │
│  │  - State monitoring + screenshot interpretation      │  │
│  │  - Human handoff protocol                            │  │
│  │  - Error recovery (QCAD not running, bridge down)    │  │
│  │  - When to use ezdxf vs QCAD bridge                  │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────┘
```

### 4.2 QCAD Bridge Plugin (cva-bridge.js)

This ECMAScript add-on runs inside the QCAD process. It opens a TCP server using Qt’s networking classes (which are fully accessible from QCAD’s scripting environment) and handles JSON-RPC commands from the Python MCP server.

```javascript
// cva-bridge.js — QCAD ECMAScript add-on
// Loaded via: qcad -exec cva-bridge.js
// Or installed in scripts/Misc/CVABridge/

include("scripts/simple.js");

var CVABridge = {
    server: undefined,
    clients: [],
    eventLog: [],
    
    PORT: 23405,
    
    init: function() {
        // Start TCP server using Qt networking
        this.server = new QTcpServer();
        this.server.newConnection.connect(this, "onNewConnection");
        
        if (!this.server.listen(
                new QHostAddress(QHostAddress.LocalHost), this.PORT)) {
            qDebug("CVA Bridge: Failed to start on port " + this.PORT);
            return;
        }
        qDebug("CVA Bridge: Listening on localhost:" + this.PORT);
        
        // Install document listeners
        this.installDocumentListeners();
    },
    
    onNewConnection: function() {
        var socket = this.server.nextPendingConnection();
        this.clients.push(socket);
        socket.readyRead.connect(this, function() {
            this.handleData(socket);
        });
        socket.disconnected.connect(this, function() {
            var idx = this.clients.indexOf(socket);
            if (idx !== -1) this.clients.splice(idx, 1);
        });
    },
    
    handleData: function(socket) {
        var data = socket.readAll().toString();
        var lines = data.split("\n");
        for (var i = 0; i < lines.length; i++) {
            if (lines[i].trim() === "") continue;
            try {
                var request = JSON.parse(lines[i]);
                var result = this.dispatch(request);
                socket.write(JSON.stringify(result) + "\n");
            } catch (e) {
                socket.write(JSON.stringify({
                    id: request ? request.id : null,
                    error: e.toString()
                }) + "\n");
            }
        }
    },
    
    dispatch: function(request) {
        var method = request.method;
        var params = request.params || {};
        var result;
        
        switch (method) {
            case "execute":
                result = this.executeJS(params.code);
                break;
            case "state":
                result = this.getState();
                break;
            case "entities":
                result = this.getEntities(params.filter);
                break;
            case "capture":
                result = this.captureViewport(params);
                break;
            case "events":
                result = this.getRecentEvents(params.since || 0);
                break;
            default:
                return { id: request.id, error: "Unknown method: " + method };
        }
        
        return { id: request.id, result: result };
    },
    
    executeJS: function(code) {
        // Execute arbitrary JS in QCAD context
        // Wraps in transaction for atomicity
        try {
            startTransaction();
            var result = eval(code);
            endTransaction();
            return { success: true, result: String(result) };
        } catch (e) {
            return { success: false, error: e.toString() };
        }
    },
    
    getState: function() {
        var doc = getDocument();
        var di = getDocumentInterface();
        
        return {
            filename: doc.getFileName(),
            entityCount: doc.queryAllEntities().length,
            layers: this.getLayerList(doc),
            viewport: this.getViewportBounds(di),
            modified: doc.isModified(),
            selection: doc.querySelectedEntities().length
        };
    },
    
    getEntities: function(filter) {
        var doc = getDocument();
        var ids;
        
        if (filter && filter.layer) {
            ids = doc.queryLayerEntities(
                doc.getLayerId(filter.layer));
        } else {
            ids = doc.queryAllEntities();
        }
        
        var entities = [];
        for (var i = 0; i < ids.length && i < (filter.limit || 500); i++) {
            var entity = doc.queryEntity(ids[i]);
            entities.push({
                id: ids[i],
                type: entity.getType(),
                layer: entity.getLayerName(),
                // Bounding box in drawing coordinates
                bbox: this.entityBBox(entity)
            });
        }
        return entities;
    },
    
    captureViewport: function(params) {
        // Use QCAD's built-in export capability
        var di = getDocumentInterface();
        var path = params.output || "/tmp/cva-viewport.png";
        var width = params.width || 2000;
        var height = params.height || 1500;
        
        // Export current view to PNG
        var scene = di.getGraphicsScene();
        var view = di.getGraphicsViewForExport();
        
        // dwg2bmp approach for reliable rendering
        var exporter = new RImageExporterFactory();
        // ... (rendering details depend on QCAD version)
        
        return { path: path, width: width, height: height };
    },
    
    // --- Document change listeners ---
    
    installDocumentListeners: function() {
        var di = getDocumentInterface();
        if (!di) return;
        
        var self = this;
        
        // Listen for entity changes
        di.addTransactionListener({
            transactionUpdated: function(transaction) {
                var affected = transaction.getAffectedObjects();
                self.pushEvent("transaction", {
                    added: transaction.getAddedObjects().length,
                    modified: transaction.getModifiedObjects().length,
                    timestamp: Date.now()
                });
            }
        });
    },
    
    pushEvent: function(type, data) {
        var event = {
            type: type,
            data: data,
            timestamp: Date.now()
        };
        this.eventLog.push(event);
        
        // Keep last 1000 events
        if (this.eventLog.length > 1000) {
            this.eventLog = this.eventLog.slice(-500);
        }
        
        // Push to all connected clients
        var msg = JSON.stringify({ event: event }) + "\n";
        for (var i = 0; i < this.clients.length; i++) {
            try {
                this.clients[i].write(msg);
            } catch (e) { /* client disconnected */ }
        }
    },
    
    getRecentEvents: function(since) {
        return this.eventLog.filter(function(e) {
            return e.timestamp > since;
        });
    },
    
    getLayerList: function(doc) {
        var layers = [];
        var ids = doc.queryAllLayers();
        for (var i = 0; i < ids.length; i++) {
            var layer = doc.queryLayer(ids[i]);
            layers.push({
                name: layer.getName(),
                color: layer.getColor().name(),
                frozen: layer.isFrozen(),
                locked: layer.isLocked()
            });
        }
        return layers;
    },
    
    getViewportBounds: function(di) {
        // Return current viewport in drawing coordinates
        var view = di.getLastKnownViewWithFocus();
        if (!view) return null;
        var box = view.getBox();
        return {
            minX: box.getMinimum().x,
            minY: box.getMinimum().y,
            maxX: box.getMaximum().x,
            maxY: box.getMaximum().y
        };
    },
    
    entityBBox: function(entity) {
        var bb = entity.getBoundingBox();
        return {
            minX: bb.getMinimum().x,
            minY: bb.getMinimum().y,
            maxX: bb.getMaximum().x,
            maxY: bb.getMaximum().y
        };
    }
};

// Auto-start the bridge
CVABridge.init();
```

### 4.3 MCP Server (cva-qcad-mcp.py)

The Python MCP server wraps the TCP bridge and exposes 5 primitive tools to Claude Code. All tool outputs are saved to files rather than returned inline, preserving the agent’s context window.

```python
"""
cva-qcad-mcp — MCP server bridging Claude Code to QCAD.

5 primitive tools. All intelligence lives in Claude Code Skills.
All outputs saved to files for context window preservation.

Usage in .claude/settings.json:
{
    "mcpServers": {
        "qcad": {
            "command": "python",
            "args": ["scripts/qcad/cva-qcad-mcp.py"]
        }
    }
}
"""

import json
import socket
import time
from pathlib import Path
from datetime import datetime

QCAD_HOST = "localhost"
QCAD_PORT = 23405
OUTPUT_DIR = Path("working/qcad-outputs")

class QCADBridge:
    """TCP client to QCAD's cva-bridge.js server."""
    
    def __init__(self):
        self.sock = None
        self.request_id = 0
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    def connect(self):
        if self.sock:
            return True
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.connect((QCAD_HOST, QCAD_PORT))
            self.sock.settimeout(10.0)
            return True
        except ConnectionRefusedError:
            self.sock = None
            return False
    
    def send(self, method, params=None):
        if not self.connect():
            return {"error": "QCAD not running or bridge not loaded"}
        
        self.request_id += 1
        request = {
            "id": self.request_id,
            "method": method,
            "params": params or {}
        }
        
        self.sock.sendall((json.dumps(request) + "\n").encode())
        
        # Read response (newline-delimited JSON)
        buffer = b""
        while b"\n" not in buffer:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("QCAD disconnected")
            buffer += chunk
        
        response = json.loads(buffer.decode().strip())
        return response.get("result", response)
    
    def save_output(self, tool_name, data):
        """Save tool output to file for context preservation."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{tool_name}_{timestamp}.json"
        path = OUTPUT_DIR / filename
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        return str(path)


bridge = QCADBridge()


# --- MCP Tool Handlers ---

def qcad_execute(code: str) -> dict:
    """
    Execute JavaScript code in the running QCAD context.
    
    Uses QCAD's Simple API or low-level RDocument API.
    Wrapped in a transaction for atomicity.
    
    Args:
        code: ECMAScript code string to execute in QCAD
    
    Returns:
        {success: bool, result: str, output_file: str}
    """
    result = bridge.send("execute", {"code": code})
    output_file = bridge.save_output("execute", {
        "code": code,
        "result": result,
        "timestamp": time.time()
    })
    return {**result, "output_file": output_file}


def qcad_state() -> dict:
    """
    Get current QCAD drawing state snapshot.
    
    Returns filename, entity count, layer list,
    viewport bounds, modification status, selection count.
    
    Returns:
        {state: dict, output_file: str}
    """
    result = bridge.send("state")
    output_file = bridge.save_output("state", result)
    return {"state": result, "output_file": output_file}


def qcad_entities(layer: str = None, limit: int = 500) -> dict:
    """
    Query entities in the current drawing.
    
    Args:
        layer: filter by layer name (optional)
        limit: max entities to return (default 500)
    
    Returns:
        {entities: list, count: int, output_file: str}
    """
    result = bridge.send("entities", {
        "filter": {"layer": layer, "limit": limit}
    })
    output_file = bridge.save_output("entities", result)
    return {"entities": result, "count": len(result), "output_file": output_file}


def qcad_capture(output: str = None, width: int = 2000, 
                 height: int = 1500) -> dict:
    """
    Capture QCAD viewport as PNG screenshot.
    
    The captured image shows exactly what the human sees.
    Saved to file — agent can view inline via Claude Code.
    
    Args:
        output: PNG file path (default: auto-generated)
        width: image width in pixels
        height: image height in pixels
    
    Returns:
        {path: str, width: int, height: int}
    """
    if not output:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = str(OUTPUT_DIR / f"capture_{timestamp}.png")
    
    result = bridge.send("capture", {
        "output": output,
        "width": width,
        "height": height
    })
    return result


def qcad_events(since: float = 0) -> dict:
    """
    Get recent document change events from QCAD.
    
    Used during collaborative editing (Phase 6) to monitor
    human edits in real-time.
    
    Args:
        since: timestamp (ms since epoch) to filter from
    
    Returns:
        {events: list, count: int, output_file: str}
    """
    result = bridge.send("events", {"since": since})
    output_file = bridge.save_output("events", result)
    return {"events": result, "count": len(result), "output_file": output_file}
```

### 4.4 Screenshot & Visual State Awareness

The agent accesses QCAD’s visual state through two complementary channels:

**Programmatic state** (structured, precise): The `qcad_state` and `qcad_entities` tools return JSON — entity coordinates, layer lists, viewport bounds, selection state. Used for validation, spatial queries, and precise coordinate work.

**Visual state** (spatial reasoning, gestalt): The `qcad_capture` tool produces PNG screenshots showing exactly what the human sees. Used for “does this look right?” checks, spatial relationship assessment, and monitoring human edits. Screenshots are saved to files and viewable inline by Claude Code.

For DXF-to-PNG rendering without the GUI running, QCAD’s `dwg2bmp` command-line tool provides full control:

```bash
# Render DXF to PNG with specific settings
dwg2bmp -b white -a -r 10 -o output.png drawing.dxf

# Render specific layers only
dwg2bmp -b white -a -r 10 -layer "L-BLDG-FOOT,L-POOL-EDGE" \
    -o buildings_and_pools.png drawing.dxf

# High-resolution render for detail verification
dwg2bmp -b white -a -r 50 -o detail.png drawing.dxf
```

### 4.5 Copilot Mode: Bidirectional Monitoring

During Phase 6 (Collaborative Editing), the bridge enables true copilot behavior:

**Agent monitors human:**

- `qcad_events` detects entity add/modify/delete in real-time
- Agent compares changes against DuckDB validation rules
- Agent flags if human accidentally breaks topological constraints
- Agent suggests snapping corrections when geometry is close but not aligned

**Human monitors agent:**

- Agent corrections during Phase 6b appear live in the QCAD GUI
- Agent uses `qcad_execute` with QCAD Simple API for edits
- Human sees lines being drawn, entities being moved in real-time
- Agent explains every correction in the reasoning chain

**Handoff protocol:**

```
Agent → Human: "Your turn. Buildings complete (12/12 validated).
               Pools need manual curves at tiles C3-C4.
               I'm watching — I'll validate as you draw."

Human edits in QCAD GUI...

Agent (monitoring): "Pool edge at (1420, 890) is 3.2 ft from 
                     building footprint. Code requires 5 ft minimum
                     setback. Want me to adjust?"

Human → Agent: "Yes, fix it"

Agent (via bridge): qcad_execute("move(entityId, 1.8, 0)")
```

-----

## 5. DuckDB Spatial: The Central Nervous System

DuckDB with the spatial extension is the **single source of truth** for the entire pipeline. It serves three simultaneous roles:

1. **Spatial database** — stores every extracted primitive with geometry in both pixel and real-world coordinates, enabling SQL-powered relationship validation across the entire drawing
1. **Deterministic analysis engine** — runs validation rules that catch errors systematically rather than hoping the agent notices them visually
1. **Session working memory** — holds the agent’s reasoning chains, mathematical functions, viewport state, and extraction progress, functioning as the agent’s context window for the active session

### 5.1 Schema

```sql
INSTALL spatial; LOAD spatial;

----------------------------------------------------------------------
-- SOURCE IMAGE METADATA & SCALE CALIBRATION
----------------------------------------------------------------------
CREATE TABLE drawing_meta (
    drawing_id        VARCHAR PRIMARY KEY,
    source_file       VARCHAR,
    image_width_px    INTEGER,
    image_height_px   INTEGER,
    -- Scale calibration: the bridge between pixels and feet
    scale_px_per_ft   DOUBLE,
    scale_origin_x_px DOUBLE,           -- pixel coords of CAD origin (0,0)
    scale_origin_y_px DOUBLE,
    rotation_deg      DOUBLE DEFAULT 0, -- sheet rotation vs true north
    calibration_method VARCHAR,         -- 'scale_bar' | 'known_dimension' | 'gis'
    calibration_confidence DOUBLE,
    calibration_notes  VARCHAR
);

----------------------------------------------------------------------
-- EXTRACTED PRIMITIVES — every geometric element
----------------------------------------------------------------------
CREATE TABLE primitives (
    element_id         VARCHAR PRIMARY KEY,
    drawing_id         VARCHAR REFERENCES drawing_meta(drawing_id),
    layer              VARCHAR,          -- L-BLDG-FOOT, L-POOL-EDGE, etc.
    element_type       VARCHAR,          -- building, pool, tree, parking_stall
    sub_type           VARCHAR,          -- rectangular, organic, arc, circle
    geom_px            GEOMETRY,         -- pixel-space geometry
    geom_ft            GEOMETRY,         -- real-world feet (computed via affine)
    source_tile        VARCHAR,          -- which grid tile (B2, C3, etc.)
    extraction_method  VARCHAR,          -- 'agent_vision', 'opencv', 'hough'
    confidence         DOUBLE,
    validated          BOOLEAN DEFAULT FALSE,
    validation_notes   VARCHAR,
    version            INTEGER DEFAULT 1,
    created_at         TIMESTAMP DEFAULT now()
);

----------------------------------------------------------------------
-- RAW POINT OBSERVATIONS — agent's coordinate picks before fitting
----------------------------------------------------------------------
CREATE TABLE point_observations (
    obs_id            INTEGER PRIMARY KEY,
    element_id        VARCHAR REFERENCES primitives(element_id),
    seq_order         INTEGER,           -- order along curve/polygon
    x_px              DOUBLE,
    y_px              DOUBLE,
    x_ft              DOUBLE,            -- computed from scale
    y_ft              DOUBLE,
    zoom_level        INTEGER,           -- 0=sheet, 1=tile, 2=detail
    grid_spacing_used INTEGER,           -- px spacing of grid when observed
    observation_note  VARCHAR            -- 'corner', 'tangent_point', 'arc_midpoint'
);

----------------------------------------------------------------------
-- REASONING CHAINS — the agent's thought process, stored for reflection
----------------------------------------------------------------------
CREATE TABLE reasoning_chains (
    chain_id          INTEGER PRIMARY KEY,
    element_id        VARCHAR,           -- NULL if general reasoning
    step_number       INTEGER,
    timestamp         TIMESTAMP DEFAULT now(),
    reasoning_type    VARCHAR,           -- 'survey', 'classify', 'extract',
                                         -- 'validate', 'correct', 'calibrate'
    thought           VARCHAR,           -- the agent's reasoning text
    decision          VARCHAR,           -- what was decided
    confidence        DOUBLE,
    evidence          VARCHAR,           -- what supported the decision
    outcome           VARCHAR            -- NULL until validated, then 'confirmed'|'revised'
);

----------------------------------------------------------------------
-- MATHEMATICAL FUNCTIONS — deterministic algorithms the agent invokes
----------------------------------------------------------------------
CREATE TABLE math_functions (
    func_id           VARCHAR PRIMARY KEY,
    func_name         VARCHAR,           -- 'fit_rectangle', 'fit_arc_3pt', etc.
    description       VARCHAR,
    input_schema      VARCHAR,           -- JSON schema of expected inputs
    output_schema     VARCHAR,           -- JSON schema of outputs
    python_source     VARCHAR,           -- the actual function code
    validated         BOOLEAN DEFAULT TRUE,
    version           INTEGER DEFAULT 1
);

----------------------------------------------------------------------
-- SPATIAL VALIDATION RULES
----------------------------------------------------------------------
CREATE TABLE validation_rules (
    rule_id           VARCHAR PRIMARY KEY,
    rule_sql          VARCHAR,           -- the spatial query
    rule_description  VARCHAR,
    severity          VARCHAR,           -- 'error', 'warning', 'info'
    domain            VARCHAR            -- 'topology', 'dimension', 'relation'
);

----------------------------------------------------------------------
-- VALIDATION RESULTS LOG
----------------------------------------------------------------------
CREATE TABLE validation_results (
    result_id         INTEGER PRIMARY KEY,
    rule_id           VARCHAR REFERENCES validation_rules(rule_id),
    element_a         VARCHAR,
    element_b         VARCHAR,
    result_value      DOUBLE,
    passed            BOOLEAN,
    detail            VARCHAR,
    checked_at        TIMESTAMP DEFAULT now()
);

----------------------------------------------------------------------
-- VIEWPORT STATE — agent's spatial awareness
----------------------------------------------------------------------
CREATE TABLE viewport_state (
    state_id          INTEGER PRIMARY KEY,
    timestamp         TIMESTAMP DEFAULT now(),
    tile_id           VARCHAR,
    origin_x_px       INTEGER,
    origin_y_px       INTEGER,
    width_px          INTEGER,
    height_px         INTEGER,
    zoom_level        INTEGER,
    active_element_id VARCHAR
);
```

### 5.2 Scale Calibration System

Three independent sources, cross-checked for agreement:

**Source 1 — Graphic Scale Bar.** The drawing’s bar scale (e.g. 1” = 40’-0”) is measured in pixels. If the 40’ segment spans 320px → `scale_px_per_ft = 8.0`.

**Source 2 — Known Dimension from GIS.** A building measured in Google Earth at 19.58m (64.24 ft) is measured in pixels on the source image. If it spans 510px → `scale_px_per_ft = 7.94`.

**Source 3 — Internal Dimensions.** Any visible dimension callouts in the drawing provide ground truth.

If all three agree within 2%, average them. If they disagree, the agent flags the discrepancy and halts — scale errors propagate to every element.

```sql
-- Affine transform: pixel geometry → real-world feet
-- Y-axis flips (image Y-down → CAD Y-up), origin shifts to property corner
UPDATE primitives
SET geom_ft = ST_Affine(
    geom_px,
    1.0 / m.scale_px_per_ft,   -- scale X
    0,                          -- no shear
    0,                          -- no shear
    -1.0 / m.scale_px_per_ft,  -- scale Y (negative = flip)
    -m.scale_origin_x_px / m.scale_px_per_ft,   -- X offset
     m.scale_origin_y_px / m.scale_px_per_ft    -- Y offset
)
FROM drawing_meta m
WHERE primitives.drawing_id = m.drawing_id;
```

### 5.3 Validation Rules

```sql
INSERT INTO validation_rules VALUES
-- TOPOLOGY
('no_building_overlap',
 $$SELECT a.element_id, b.element_id,
          ST_Area(ST_Intersection(a.geom_ft, b.geom_ft)) as overlap_sqft
   FROM primitives a, primitives b
   WHERE a.element_id < b.element_id
     AND a.element_type = 'building' AND b.element_type = 'building'
     AND ST_Intersects(a.geom_ft, b.geom_ft)$$,
 'Buildings must not overlap', 'error', 'topology'),

('all_inside_property',
 $$SELECT p.element_id, p.element_type
   FROM primitives p, primitives b
   WHERE b.element_type = 'property_boundary'
     AND p.element_type NOT IN ('property_boundary','road','sidewalk')
     AND NOT ST_Within(p.geom_ft, ST_Buffer(b.geom_ft, 1.0))$$,
 'All elements must be within property boundary', 'error', 'topology'),

('no_trees_in_buildings',
 $$SELECT t.element_id as tree, b.element_id as building
   FROM primitives t, primitives b
   WHERE t.element_type = 'tree' AND b.element_type = 'building'
     AND ST_Within(t.geom_ft, b.geom_ft)$$,
 'Trees cannot be inside buildings', 'error', 'topology'),

-- DIMENSIONAL SANITY
('building_area_check',
 $$SELECT element_id, ST_Area(geom_ft) as sqft
   FROM primitives
   WHERE element_type = 'building'
     AND (ST_Area(geom_ft) < 200 OR ST_Area(geom_ft) > 50000)$$,
 'Building area should be 200-50,000 sqft', 'warning', 'dimension'),

('parking_stall_width',
 $$SELECT element_id, ST_Length(geom_ft) as width
   FROM primitives
   WHERE element_type = 'parking_stall'
     AND ST_Length(geom_ft) NOT BETWEEN 8.0 AND 10.0$$,
 'Parking stalls should be 8-10 ft wide', 'warning', 'dimension'),

('lazy_river_width_consistency',
 $$WITH centerline AS (
     SELECT element_id, geom_ft FROM primitives
     WHERE element_type = 'lazy_river' AND sub_type = 'centerline'
   ), edges AS (
     SELECT element_id, geom_ft FROM primitives
     WHERE element_type = 'lazy_river' AND sub_type = 'edge'
   )
   SELECT c.element_id,
          MIN(ST_Distance(ST_PointN(c.geom_ft, n), e.geom_ft)) as min_half_width,
          MAX(ST_Distance(ST_PointN(c.geom_ft, n), e.geom_ft)) as max_half_width
   FROM centerline c, edges e,
        generate_series(1, ST_NPoints(c.geom_ft)) as n
   GROUP BY c.element_id
   HAVING MAX(...) - MIN(...) > 2.0$$,
 'Lazy river should maintain roughly constant width (±2 ft)', 'warning', 'dimension'),

-- RELATIONAL
('pool_setback',
 $$SELECT p.element_id,
          ST_Distance(p.geom_ft, b.geom_ft) as setback_ft
   FROM primitives p, primitives b
   WHERE p.element_type LIKE 'pool%'
     AND b.element_type = 'property_boundary'
     AND ST_Distance(p.geom_ft, b.geom_ft) < 5.0$$,
 'Pools should be >5 ft from property line', 'warning', 'relation');
```

### 5.4 Reasoning Chain Storage

The agent logs every significant decision to DuckDB. This serves three purposes: the agent can reflect on its own reasoning during extraction, validation can trace *why* a particular coordinate was chosen, and the full chain persists into long-term memory.

```sql
-- Agent logs its survey reasoning
INSERT INTO reasoning_chains VALUES (
    1, NULL, 1, now(), 'survey',
    'Level 0 view shows two rectangular buildings in tiles B1-B2 and C3-D3. 
     The B1-B2 building appears aligned to sheet horizontal. The C3-D3 building 
     appears rotated approximately 8° clockwise based on its relationship to 
     the adjacent parking lot.',
    'Extract B1-B2 building first (simpler geometry, axis-aligned)',
    0.90,
    'Building edges align with grid lines at Level 0',
    NULL
);

-- Agent logs a geometric decision with the math function used
INSERT INTO reasoning_chains VALUES (
    2, 'bldg_01', 2, now(), 'extract',
    'Identified 4 corners at Level 1: (1402,682), (1522,680), (1524,764), (1404,766). 
     Corners suggest heading of 359.0°. Applied fit_rectangle with orthogonal constraint. 
     Residual: max 2.1px from observed points.',
    'Accept fitted rectangle. Heading: 359.0°, dims: 120.2 × 84.0 px',
    0.92,
    'All 4 corners within ±3px of fitted rectangle. Right-angle residual < 0.5°',
    NULL
);
```

### 5.5 Mathematical Functions Registry

Deterministic geometry algorithms are stored in DuckDB so the agent can invoke them by name rather than reinventing them each session. These never change unless explicitly versioned.

```sql
INSERT INTO math_functions VALUES (
    'fit_rect_ortho',
    'fit_rectangle_orthogonal',
    'Fit a rectangle with enforced right angles to 4+ observed points. 
     Uses least-squares to find best-fit heading, then constrains all 
     corners to exact 90° angles at that heading.',
    '{"points": [[x,y], ...], "min_points": 4}',
    '{"corners": [[x,y]×4], "heading_deg": float, "width": float, 
      "height": float, "max_residual_px": float}',
    $$
import numpy as np
from scipy.optimize import minimize_scalar

def fit_rectangle_orthogonal(points):
    pts = np.array(points)
    centroid = pts.mean(axis=0)
    
    def residual(theta):
        R = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta),  np.cos(theta)]])
        rotated = (pts - centroid) @ R.T
        x_min, y_min = rotated.min(axis=0)
        x_max, y_max = rotated.max(axis=0)
        corners_rot = np.array([[x_min,y_min],[x_max,y_min],
                                [x_max,y_max],[x_min,y_max]])
        dists = np.min(np.linalg.norm(
            rotated[:,None,:] - corners_rot[None,:,:], axis=2), axis=1)
        return dists.max()
    
    result = minimize_scalar(residual, bounds=(0, np.pi/2), method='bounded')
    theta = result.x
    R = np.array([[np.cos(theta), -np.sin(theta)],
                   [np.sin(theta),  np.cos(theta)]])
    rotated = (pts - centroid) @ R.T
    x_min, y_min = rotated.min(axis=0)
    x_max, y_max = rotated.max(axis=0)
    corners_rot = np.array([[x_min,y_min],[x_max,y_min],
                            [x_max,y_max],[x_min,y_max]])
    corners = corners_rot @ R + centroid
    
    return {
        "corners": corners.tolist(),
        "heading_deg": np.degrees(theta),
        "width": float(x_max - x_min),
        "height": float(y_max - y_min),
        "max_residual_px": float(result.fun)
    }
    $$,
    TRUE, 1
);
```

-----

## 6. Memory Architecture

CVA uses a five-layer memory hierarchy. Each layer has a distinct purpose, persistence scope, and access pattern.

```
┌──────────────────────────────────────────────────────────┐
│                    MEMORY HIERARCHY                       │
│                                                          │
│  L1  DuckDB In-Process         ← Working Memory          │
│      (spatial data, reasoning chains, math functions,    │
│       viewport state, validation results)                │
│      Scope: single extraction session                    │
│      Access: SQL queries, sub-millisecond                │
│                                                          │
│  L2  Claude Code Hooks         ← Deterministic Saves     │
│      (PreCompact, PostToolUse, SessionEnd)               │
│      Scope: session transitions                          │
│      Access: automatic, no agent decision needed         │
│                                                          │
│  L3  CLAUDE.md / MEMORY.md     ← Project Knowledge       │
│      (domain conventions, layer standards, calibration   │
│       data, lessons learned, geometric constraints)      │
│      Scope: persistent across all sessions               │
│      Access: loaded at session start, 200-line index     │
│                                                          │
│  L4  MemVid v2 (.mv2)          ← Long-Term Memory        │
│      (full session archives, reasoning chain history,    │
│       searchable via BM25 + vector, time-travel replay)  │
│      Scope: entire project lifetime                      │
│      Access: semantic search, sub-5ms retrieval          │
│                                                          │
│  L5  CommitReel (.tape.mv2)    ← Version Control          │
│      (point-in-time snapshots of DuckDB + DXF + config)  │
│      Scope: entire project lifetime                      │
│      Access: timeline scrubbing, "Run This Moment"       │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

### 6.1 L1 — DuckDB Working Memory

DuckDB is the agent’s context window during an extraction session. Everything the agent knows, decides, observes, and validates lives here in queryable form. Unlike an LLM context window that fills and compacts, DuckDB has no token limit — the agent can store thousands of point observations, hundreds of reasoning steps, and the complete spatial state of the drawing without any information loss.

When the agent needs to reflect, it queries its own reasoning:

```sql
-- "What did I decide about this element and why?"
SELECT step_number, reasoning_type, thought, decision, confidence
FROM reasoning_chains
WHERE element_id = 'bldg_01'
ORDER BY step_number;

-- "Which elements still need validation?"
SELECT element_id, element_type, confidence
FROM primitives
WHERE validated = FALSE
ORDER BY confidence ASC;  -- least confident first

-- "What math function should I use for this shape?"
SELECT func_name, description, input_schema
FROM math_functions
WHERE func_name LIKE '%arc%';
```

### 6.2 L2 — Claude Code Hooks

Hooks provide **deterministic** saves at lifecycle boundaries. The agent doesn’t choose to save — it happens automatically.

```json
{
  "hooks": {
    "SessionStart": [{
      "hooks": [{
        "type": "command",
        "command": ".claude/hooks/cva-session-start.sh"
      }]
    }],
    "PreCompact": [{
      "matcher": "auto",
      "hooks": [{
        "type": "command",
        "command": ".claude/hooks/cva-pre-compact.sh"
      }]
    }],
    "SessionEnd": [{
      "hooks": [{
        "type": "command",
        "command": ".claude/hooks/cva-session-end.sh"
      }]
    }]
  }
}
```

**SessionStart hook** (`cva-session-start.sh`):

```bash
#!/bin/bash
# 1. Initialize or reconnect DuckDB
python scripts/memory/init_duckdb.py "$PWD/working/session.duckdb"

# 2. Load last session's handover if it exists
if [ -f working/handover.md ]; then
    echo "Previous session handover available at working/handover.md"
fi

# 3. Query MemVid for relevant prior sessions on this drawing
python scripts/memory/memvid_context.py \
    --memory "$PWD/memory/cva.mv2" \
    --query "extraction progress $(basename $PWD)" \
    --top-k 5 \
    > /tmp/cva-prior-context.txt

# 4. Inject via additionalContext
jq -n --rawfile ctx /tmp/cva-prior-context.txt \
    '{"hookSpecificOutput": {"additionalContext": $ctx}}'

# 5. Check if QCAD bridge is available (non-blocking)
python -c "
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.connect(('localhost', 23405))
    print('QCAD bridge: CONNECTED')
    s.close()
except:
    print('QCAD bridge: NOT AVAILABLE (ezdxf-only mode)')
" 2>/dev/null
```

**PreCompact hook** (`cva-pre-compact.sh`):

```bash
#!/bin/bash
# Context window is about to be compressed — snapshot everything

# 1. Export DuckDB state summary
python scripts/memory/export_handover.py \
    --db working/session.duckdb \
    --output working/handover.md

# 2. CommitReel checkpoint
npx commitreel checkpoint "pre-compact: $(date -Iseconds)" \
    --out memory/cva.tape.mv2

# 3. Append reasoning chains to MemVid
python scripts/memory/flush_to_memvid.py \
    --db working/session.duckdb \
    --memory memory/cva.mv2 \
    --table reasoning_chains
```

**SessionEnd hook** (`cva-session-end.sh`):

```bash
#!/bin/bash
# Session is ending — archive everything to long-term memory

# 1. Full DuckDB → MemVid flush
python scripts/memory/flush_to_memvid.py \
    --db working/session.duckdb \
    --memory memory/cva.mv2 \
    --tables "reasoning_chains,primitives,validation_results,point_observations"

# 2. CommitReel final checkpoint
npx commitreel checkpoint "session-end: $(date -Iseconds)" \
    --out memory/cva.tape.mv2

# 3. Update MEMORY.md with session summary
python scripts/memory/update_memory_md.py \
    --db working/session.duckdb \
    --output .claude/projects/cva/memory/MEMORY.md
```

### 6.3 L3 — Project Memory (CLAUDE.md + MEMORY.md)

These markdown files encode persistent domain knowledge that loads automatically at every session start.

**AGENTS.md** (symlinked as CLAUDE.md):

```markdown
# CVA Pipeline — Agent Instructions

## Identity
You are CVA, a CAD Vectorization Agent. You convert raster construction 
drawings to production-quality DXF files.

## CAD Engine Selection (DO NOT OVERRIDE)
- Phases 1-4 (extraction): Use ezdxf via CADWriter
- Phase 5 (sync): Push DXF to QCAD via bridge
- Phase 6 (collaboration): Use QCAD bridge for monitoring + corrections
- If QCAD bridge unavailable: complete Phases 1-4, save DXF for later

## Domain Constraints
- Buildings have right-angle corners unless explicitly noted
- Parking stalls are parallel and equally spaced (8-10 ft width)
- Lazy rivers maintain roughly constant channel width
- Pool decks are closed polygons, never open polylines
- Trees are BLOCK INSERT references, not traced geometry
- Property boundaries are the outermost closed polyline

## Layer Standards
| Layer Name      | Color | Entity Types              |
|----------------|-------|---------------------------|
| L-BLDG-FOOT    | 7     | Closed polylines          |
| L-POOL-EDGE    | 4     | Closed polylines, arcs    |
| L-POOL-DECK    | 8     | Hatched closed regions    |
| L-PLNT-TREE    | 3     | Block inserts             |
| L-PKNG-STALL   | 9     | Lines, polylines          |
| L-WALK         | 8     | Polylines                 |
| L-PROP-BNDY    | 1     | Closed polyline (dashed)  |
| L-LAZY-RIVER   | 4     | Paired polylines          |

## Extraction Protocol
1. Always start with Level 0 survey before touching geometry
2. Extract one element at a time, validate before next
3. Log every decision to reasoning_chains table
4. Use math_functions from DuckDB, never re-derive algorithms
5. When uncertain, zoom to Level 2 before guessing
6. If confidence < 0.7, flag for human review

## Scale Calibration
- Must achieve 3-source agreement within 2% before extraction
- Sources: graphic scale bar, GIS measurement, internal dimensions
- Run calibration validation after every 10 elements extracted

## QCAD Bridge Protocol
- Check bridge availability at session start (non-blocking)
- Never block extraction waiting for QCAD
- At Phase 5 gate: push DXF, capture viewport, confirm visual match
- During Phase 6: poll events every 5 seconds while human editing
- All bridge outputs → saved to working/qcad-outputs/ (context preservation)
```

**MEMORY.md** (auto-maintained, capped at 200 lines for index):

```markdown
# CVA Session Memory Index

## Active Drawing: Meridiana Adventure Cove L1.1
- Source: L1.1_landscape.png (4000×2500px)
- Scale: 7.97 px/ft (calibrated 2026-02-26, 3-source agreement: 1.2%)
- Elements discovered: 28 total (see session.duckdb for full inventory)
- Elements extracted: 12 / 28
- Last session: 2026-02-26T23:30:00Z

## Calibration History
- Scale bar measurement: 8.0 px/ft (40' segment = 320px)
- GIS known dimension: 7.94 px/ft (building = 510px / 64.24ft)
- Internal dimension: 7.97 px/ft (parking stall callout 9'=71.7px)
- Adopted: 7.97 px/ft (weighted average)

## Learned Patterns
- Building corners at Level 1 (25px grid) achievable to ±3px
- Pool curves need Level 2 at every inflection point
- Tree detection: circle radius 8-12px, look for crosshair pattern
- Parking stall lines: Hough transform more reliable than agent vision

## Detailed Notes
→ See memory/debugging.md for extraction troubleshooting
→ See memory/calibration.md for scale methodology details
→ See memory/qcad-bridge.md for QCAD integration patterns
```

### 6.4 L4 — MemVid v2 Long-Term Memory

MemVid v2 stores the complete history of all CVA sessions in a single portable `.mv2` file. No database server, no infrastructure — one file that can be git-committed, copied, or shared.

Key capabilities used by CVA:

- **Hybrid search** (BM25 + vector): “How did I handle the curved parking lot on the Cane Island project?” returns relevant reasoning chains from months ago
- **Entity extraction** (Memory Cards): structured SPO triplets like `(L1.1, has_scale, 7.97_px_per_ft)` enable O(1) lookups
- **Time-travel replay**: rewind to any session’s memory state to understand why a decision was made
- **Session recording**: each extraction session is a replayable sequence of frames

```python
from memvid_sdk import use, create
from pathlib import Path

MV2_PATH = "memory/cva.mv2"

def flush_reasoning_to_memvid(db_path: str):
    """Export reasoning chains from DuckDB session to MemVid LTM."""
    import duckdb
    
    conn = duckdb.connect(db_path, read_only=True)
    chains = conn.execute("""
        SELECT chain_id, element_id, reasoning_type, 
               thought, decision, confidence, evidence, outcome
        FROM reasoning_chains
        ORDER BY chain_id
    """).fetchall()
    
    mem = use('basic', MV2_PATH) if Path(MV2_PATH).exists() \
          else create(MV2_PATH, 'basic')
    
    for chain in chains:
        mem.put(
            title=f"reasoning:{chain[0]}:{chain[2]}",
            label="reasoning_chain",
            metadata={
                "element_id": chain[1],
                "reasoning_type": chain[2],
                "confidence": chain[5],
                "drawing": "L1.1"
            },
            text=f"Decision: {chain[4]}\nReasoning: {chain[3]}\nEvidence: {chain[6]}"
        )
    
    mem.seal()
    conn.close()

def query_prior_experience(query: str, top_k: int = 5) -> list:
    """Search LTM for relevant prior extraction experience."""
    mem = use('basic', MV2_PATH, read_only=True)
    results = mem.find(query, mode='hybrid', top_k=top_k)
    return results
```

### 6.5 L5 — CommitReel Version Control

CommitReel records point-in-time snapshots of the entire pipeline state into a single `.tape.mv2` file. This enables time-travel through the extraction process.

```bash
# Initialize the tape for this project
npx commitreel start --out memory/cva.tape.mv2 --web --port 23404

# Agent (or hook) creates checkpoints at key moments
npx commitreel checkpoint "calibration complete: 7.97 px/ft" \
    --out memory/cva.tape.mv2

npx commitreel checkpoint "bldg_01 extracted: 120.2x84.0 px, heading 359°" \
    --out memory/cva.tape.mv2

npx commitreel checkpoint "phase-5-gate: all validation passed, pushing to QCAD" \
    --out memory/cva.tape.mv2

# Human can scrub the timeline and restore any checkpoint
npx commitreel web --out memory/cva.tape.mv2 --port 23404
```

-----

## 7. Extraction Pipeline

### 7.1 Data Flow

```
Source Image (raster PNG/TIFF)
    │
    ▼
┌─────────────────────────────────┐
│  GRID OVERLAY SYSTEM            │
│  Level 0 → Level 1 → Level 2   │
│  (coordinate reference frames)  │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  AGENT VISION EXTRACTION        │
│  Survey → Classify → Extract    │
│  (one element at a time)        │
│                                 │
│  Logs to: reasoning_chains      │
│  Stores to: point_observations  │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  DETERMINISTIC FITTING          │
│  point_observations →           │
│  math_functions →               │
│  Shapely geometry →             │
│  INSERT INTO primitives         │
│  (geom_px)                      │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  SCALE TRANSFORM                │
│  ST_Affine(geom_px) → geom_ft  │
│  (pixel space → real-world ft)  │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  SPATIAL VALIDATION             │
│  Run all validation_rules       │
│  Log to validation_results      │
│                                 │
│  errors → loop back to extract  │
│  warnings → log and continue    │
│  all pass → proceed             │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  DXF GENERATION (ezdxf)         │
│  DuckDB geom_ft → CADWriter     │
│  → ezdxf → DXF file             │
│  (layers, blocks, hatches,      │
│   dimensions per AGENTS.md)     │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  PIXEL OVERLAY COMPARISON       │
│  Render geom_px on source image │
│  (checks extraction accuracy)   │
│                                 │
│  Uses: OpenCV overlay on source │
│  No QCAD dependency required    │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  DXF → PNG COMPARISON           │
│  Render DXF via dwg2bmp (QCAD   │
│  CLI) or ezdxf[draw] fallback   │
│  Compare against source image   │
│                                 │
│  If overlay good but DXF off →  │
│    scale calibration is wrong   │
│  If overlay is off →            │
│    extraction is wrong          │
└──────────────┬──────────────────┘
               │
               ▼
┌──────────────────────────────────────────────┐
│  ═══ PHASE 5 STAGE GATE ═══                  │
│  All validation rules pass                    │
│  All elements extracted and confirmed         │
│  DXF renders match source within tolerance    │
│                                               │
│  IF QCAD bridge available:                    │
│    CADWriter.push_to_qcad() → load DXF       │
│    Agent captures viewport → confirms match   │
│    Proceed to Phase 6                         │
│                                               │
│  IF QCAD bridge NOT available:                │
│    Save DXF to output/                        │
│    Log: "Ready for QCAD review when available"│
│    Pipeline complete (Phases 1-4 only)        │
└──────────────┬───────────────────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  PHASE 6: COLLABORATIVE EDITING │
│  QCAD GUI active (human + agent)│
│                                 │
│  Human edits in QCAD GUI        │
│  Agent monitors via bridge:     │
│   - qcad_events (change feed)   │
│   - qcad_capture (visual check) │
│   - qcad_state (entity counts)  │
│                                 │
│  Agent validates edits against  │
│  DuckDB rules in real-time      │
│                                 │
│  Agent can push corrections via │
│  qcad_execute (QCAD Simple API) │
│                                 │
│  Final output: human saves DXF  │
│  from QCAD (QCAD owns the file)│
└─────────────────────────────────┘
```

### 7.2 Element Extraction Loop (Detail)

For each element, the agent follows this sequence:

**1. Survey** (Level 0)

```
Agent views full sheet with 100px grid.
Produces semantic inventory — what exists, roughly where, geometric type.
No coordinates extracted yet.
→ Logs to reasoning_chains (type: 'survey')
```

**2. Classify and Prioritize**

```
Sort by geometric confidence:
  rectangles → straight lines → regular curves → organic shapes
Buildings before pools before rivers before planting beds.
→ Logs to reasoning_chains (type: 'classify')
```

**3. Extract** (Level 1 → Level 2 as needed)

```
Crop relevant tiles at Level 1 (25px grid).
Identify points along element boundary.
For curves: zoom to Level 2 at inflection points.
Apply geometric constraints from AGENTS.md.
→ Stores to point_observations
→ Invokes math_functions for deterministic fitting
→ Logs to reasoning_chains (type: 'extract')
→ INSERT fitted geometry into primitives (geom_px)
```

**4. Validate Immediately**

```
Render extracted element on source tile as colored overlay.
Agent visually confirms alignment.
Run relevant validation_rules against this element + all prior.
If confidence < threshold: zoom to Level 2, re-extract.
If still failing: flag for human review.
→ Logs to reasoning_chains (type: 'validate')
→ INSERT into validation_results
→ CommitReel checkpoint
```

### 7.3 Special Cases

**Hatching**: Classify pattern visually, extract boundary as polygon, tag with hatch pattern name. DXF HATCH entity with pattern — never trace individual hatch lines.

**Text**: MLLM reads directly from gridded view or OCR via Tesseract. Store as coordinate + string + height + rotation.

**Tree Symbols**: Detect circle-with-crosshairs pattern, extract center + radius, insert as BLOCK reference in DXF.

**Parking Stalls**: Hough line transform on preprocessed tile more reliable than agent vision for parallel equidistant lines.

-----

## 8. Project Structure

```
cva-pipeline/
├── AGENTS.md                        # → symlinked as CLAUDE.md
├── .claude/
│   ├── settings.json                # Hooks + MCP server config
│   ├── hooks/
│   │   ├── cva-session-start.sh
│   │   ├── cva-pre-compact.sh
│   │   └── cva-session-end.sh
│   ├── commands/
│   │   ├── vectorize.md             # /vectorize slash command
│   │   ├── validate.md              # /validate slash command
│   │   ├── calibrate.md             # /calibrate slash command
│   │   └── handoff.md               # /handoff slash command (Phase 5 gate)
│   ├── skills/
│   │   ├── grid-overlay/SKILL.md    # Multi-scale grid generation
│   │   ├── extract/SKILL.md         # Element extraction loop
│   │   ├── duckdb-spatial/SKILL.md  # DuckDB queries + validation
│   │   └── qcad-bridge/SKILL.md     # QCAD bridge usage patterns
│   └── projects/cva/memory/
│       ├── MEMORY.md                # Auto-maintained session index
│       ├── calibration.md           # Scale methodology details
│       ├── debugging.md             # Extraction troubleshooting
│       └── qcad-bridge.md           # QCAD integration patterns + lessons
│
├── scripts/
│   ├── grid/
│   │   └── overlay.py               # create_gridded_view()
│   ├── extract/
│   │   ├── fit_geometry.py          # Rectangle, arc, spline fitting
│   │   └── classify.py              # Element type classification
│   ├── cad/
│   │   ├── writer.py                # CADWriter class (ezdxf abstraction)
│   │   └── codegen.py               # DuckDB geom_ft → QCAD JS commands
│   ├── spatial/
│   │   ├── init_duckdb.py           # Schema creation
│   │   ├── validate.py              # Run validation rules
│   │   └── transform.py             # Pixel ↔ real-world conversion
│   ├── memory/
│   │   ├── init_duckdb.py           # Initialize session database
│   │   ├── export_handover.py       # DuckDB → handover.md
│   │   ├── flush_to_memvid.py       # DuckDB → MemVid v2
│   │   ├── memvid_context.py        # Query LTM for prior sessions
│   │   └── update_memory_md.py      # Auto-update MEMORY.md index
│   ├── output/
│   │   └── render_comparison.py     # Overlay validation (OpenCV on source)
│   └── qcad/
│       ├── cva-bridge.js            # QCAD ECMAScript add-on (TCP server)
│       ├── cva-qcad-mcp.py          # Python MCP server (bridge wrapper)
│       └── install-bridge.sh        # Copy cva-bridge.js into QCAD scripts/
│
├── input/                           # Source raster images
├── working/
│   ├── session.duckdb               # Active session database
│   ├── handover.md                  # Last session's handover
│   ├── grids/                       # Generated gridded views
│   ├── overlays/                    # Validation overlay images
│   └── qcad-outputs/               # Bridge tool outputs (context preservation)
├── output/                          # Final DXF files
│
├── memory/
│   ├── cva.mv2                      # MemVid v2 long-term memory
│   └── cva.tape.mv2                 # CommitReel version timeline
│
└── templates/
    ├── layers.json                  # Layer definitions
    ├── blocks/                      # DXF block definitions (trees, etc.)
    └── hatch_patterns.json          # Hatch pattern catalog
```

-----

## 9. Technology Stack

|Component             |Technology                 |Role                                                    |Phase  |Confidence|
|----------------------|---------------------------|--------------------------------------------------------|-------|----------|
|Agent harness         |Claude Code                |Reads AGENTS.md, executes pipeline, inline image viewing|All    |90%       |
|Working memory        |DuckDB + spatial ext       |Spatial database, reasoning store, session state        |All    |90%       |
|Grid system           |OpenCV + NumPy             |Generate multi-scale coordinate overlays                |1-3    |95%       |
|Geometry fitting      |SciPy + Shapely            |Deterministic rectangle/arc/spline fitting              |3-4    |85%       |
|Scale transform       |DuckDB ST_Affine           |Pixel → real-world coordinate conversion                |3-4    |90%       |
|Spatial validation    |DuckDB SQL                 |Topology, dimension, and relationship checks            |4      |90%       |
|**DXF generation**    |**ezdxf (CADWriter)**      |**DuckDB geom_ft → production DXF (autonomous)**        |**1-4**|**85%**   |
|**QCAD bridge plugin**|**ECMAScript + QTcpServer**|**TCP server inside QCAD for bidirectional IPC**        |**5-6**|**80%**   |
|**QCAD MCP server**   |**Python (cva-qcad-mcp)**  |**5 primitive tools exposing bridge to Claude Code**    |**5-6**|**80%**   |
|**QCAD CLI rendering**|**dwg2bmp**                |**DXF → PNG for comparison (no GUI required)**          |**4-5**|**85%**   |
|Live editing          |QCAD GUI + bridge          |Human-agent collaboration, bidirectional monitoring     |6      |80%       |
|Session persistence   |Claude Code Hooks          |Deterministic saves at lifecycle boundaries             |All    |90%       |
|Project knowledge     |CLAUDE.md + MEMORY.md      |Domain conventions, patterns, calibration data          |All    |90%       |
|Long-term memory      |MemVid v2 (.mv2)           |Full session archives, semantic search, replay          |All    |80%       |
|Version control       |CommitReel (.tape.mv2)     |Time-travel checkpoints, blame analysis                 |All    |80%       |
|Preprocessing         |OpenCV                     |Thresholding, skeletonization, Hough transform          |2-3    |80%       |
|Validation vision     |Gemini 3 Flash (optional)  |Agentic vision for complex validation loops             |4      |75%       |

**Bold entries** = new or changed in v2.0

-----

## 10. What to Build First

### 10.1 Phase A: Prove Extraction (ezdxf path) — ~300 lines

Same as v1. This validates that the core approach works before adding QCAD integration complexity.

1. `scripts/grid/overlay.py` — grid generation (50 lines)
1. `scripts/spatial/init_duckdb.py` — schema + math functions (100 lines)
1. `scripts/extract/fit_geometry.py` — rectangle fitting (60 lines)
1. `scripts/output/render_comparison.py` — overlay validation (40 lines)
1. `scripts/cad/writer.py` — CADWriter class (50 lines)
1. One Claude Code session: “Look at these gridded views and extract the building corners”

**Success criterion**: Building corners land within ±5px of ground truth. DXF opens in any viewer with correct geometry.

### 10.2 Phase B: Prove Bridge (QCAD path) — ~400 lines

Only after Phase A succeeds. Validates the bidirectional communication channel.

1. `scripts/qcad/cva-bridge.js` — QCAD TCP server add-on (150 lines)
1. `scripts/qcad/cva-qcad-mcp.py` — Python MCP server (200 lines)
1. `.claude/skills/qcad-bridge/SKILL.md` — agent skill (200 lines)
1. Test sequence:
- Claude Code sends `qcad_execute("addLine(0,0,100,100)")` through full chain
- Line appears in running QCAD GUI
- Agent captures screenshot via `qcad_capture`
- Agent confirms line is visible in the screenshot

**Success criterion**: Round-trip command execution + visual confirmation in under 2 seconds.

### 10.3 Phase C: End-to-End — Connect A→B

Push the Phase A DXF into QCAD via the bridge, confirm visual match, demonstrate the handoff.

1. Agent extracts buildings via ezdxf (Phase A)
1. Agent calls `CADWriter.push_to_qcad()` (Phase 5 gate)
1. Agent captures QCAD viewport, confirms match against source
1. Human edits in QCAD, agent monitors via `qcad_events`
1. Agent validates human edits against DuckDB rules

**Success criterion**: Full Phase 1→6 loop completes on two building footprints.

-----

## 11. Architecture Decisions Log

|Decision                                       |Rationale                                                                     |Alternative Considered                                                         |
|-----------------------------------------------|------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
|ezdxf for extraction, QCAD for collaboration   |Matches cognitive mode to tool: code thinking → ezdxf, shared workspace → QCAD|QCAD-only (fragile, requires GUI for batch), ezdxf-only (no live collaboration)|
|Phase-based engine selection, not agent choice |Infrastructure decision should be deterministic, not probabilistic            |Agent dynamically choosing (unpredictable, adds failure modes)                 |
|TCP socket bridge inside QCAD (Qt networking)  |In-process, sub-100ms latency, bidirectional, Qt natively supports it         |File-based IPC (high latency), WebSocket (extra dependency), D-Bus (Unix only) |
|MCP server wrapping TCP bridge                 |Claude Code native integration, thin stateless wrapper                        |Direct TCP from Claude Code (no MCP tool interface), REST API (heavier)        |
|5 primitive MCP tools + Skills for intelligence|Keeps MCP tools stable, lets Skills evolve with experience                    |Fat MCP tools with domain logic (brittle, hard to update)                      |
|All bridge outputs saved to file               |Context window preservation — bridge data can be large                        |Inline returns (fills context window with entity lists)                        |
|CADWriter abstraction over ezdxf               |Decouples extraction code from ezdxf internals, future-proofs                 |Direct ezdxf calls everywhere (tight coupling, harder to test)                 |
|dwg2bmp for DXF→PNG rendering                  |QCAD CLI tool, reliable, full control, no GUI needed                          |ezdxf[draw] (limited rendering), matplotlib (not CAD-native)                   |
|Bridge availability is non-blocking            |Extraction pipeline must work without QCAD running                            |Require QCAD for all operations (breaks batch, testing, CI)                    |

-----

*CVA Architecture v2.0 — February 2026*
*Jared + Claude — for the landscape architecture profession*
*v2.0 changes: Dual CAD engine (ezdxf + QCAD), bridge architecture, phase-based engine selection, copilot mode*