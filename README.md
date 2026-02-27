# cva-pipeline
Agentic pipeline for converting PDF or img files of CAD to DXF/DWG.

architecture:
# CVA — CAD Vectorization Agent

## Complete System Architecture v1.0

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

## 3. DuckDB Spatial: The Central Nervous System

DuckDB with the spatial extension is the **single source of truth** for the entire pipeline. It serves three simultaneous roles:

1. **Spatial database** — stores every extracted primitive with geometry in both pixel and real-world coordinates, enabling SQL-powered relationship validation across the entire drawing
1. **Deterministic analysis engine** — runs validation rules that catch errors systematically rather than hoping the agent notices them visually
1. **Session working memory** — holds the agent’s reasoning chains, mathematical functions, viewport state, and extraction progress, functioning as the agent’s context window for the active session

### 3.1 Schema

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

### 3.2 Scale Calibration System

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

### 3.3 Validation Rules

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

### 3.4 Reasoning Chain Storage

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

### 3.5 Mathematical Functions Registry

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

## 4. Memory Architecture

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

### 4.1 L1 — DuckDB Working Memory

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

### 4.2 L2 — Claude Code Hooks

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

### 4.3 L3 — Project Memory (CLAUDE.md + MEMORY.md)

These markdown files encode persistent domain knowledge that loads automatically at every session start.

**AGENTS.md** (symlinked as CLAUDE.md):

```markdown
# CVA Pipeline — Agent Instructions

## Identity
You are CVA, a CAD Vectorization Agent. You convert raster construction 
drawings to production-quality DXF files using QCAD.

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

## QCAD Requirements
- All final output reviewed in QCAD GUI before delivery
- Agent uses QCAD JavaScript API for validation renders
- Human sees agent's actions in real-time in QCAD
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
→ See memory/qcad-api.md for QCAD JavaScript patterns
```

### 4.4 L4 — MemVid v2 Long-Term Memory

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

### 4.5 L5 — CommitReel Version Control

CommitReel records point-in-time snapshots of the entire pipeline state into a single `.tape.mv2` file. This enables time-travel through the extraction process.

```bash
# Initialize the tape for this project
npx commitreel start --out memory/cva.tape.mv2 --web --port 23404

# Agent (or hook) creates checkpoints at key moments
npx commitreel checkpoint "calibration complete: 7.97 px/ft" \
    --out memory/cva.tape.mv2

npx commitreel checkpoint "bldg_01 extracted: 120.2x84.0 px, heading 359°" \
    --out memory/cva.tape.mv2

npx commitreel checkpoint "validation pass 1: 8/12 elements passing" \
    --out memory/cva.tape.mv2

# Human can scrub the timeline and restore any checkpoint
npx commitreel web --out memory/cva.tape.mv2 --port 23404
```

When validation fails on element 12, you can scrub back to the checkpoint where element 11 passed, inspect the DuckDB state at that moment, and understand exactly what went wrong — without losing any work.

-----

## 5. Extraction Pipeline

### 5.1 Data Flow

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
│  PIXEL OVERLAY COMPARISON       │
│  Render geom_px on source image │
│  (checks extraction accuracy)   │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  DXF GENERATION                 │
│  DuckDB geom_ft → ezdxf        │
│  (layers, blocks, hatches,      │
│   dimensions per AGENTS.md)     │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  DXF → PNG COMPARISON           │
│  Render DXF to PNG (via QCAD)   │
│  Compare against source image   │
│  (checks full pipeline E2E)     │
│                                 │
│  If A good but B distorted →    │
│    scale calibration is wrong   │
│  If A is off →                  │
│    extraction is wrong          │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  QCAD GUI HANDOFF               │
│  Open DXF in QCAD               │
│  Human reviews, agent assists   │
│  via QCAD JavaScript API        │
│  Live, real-time collaboration  │
└─────────────────────────────────┘
```

### 5.2 Element Extraction Loop (Detail)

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

### 5.3 Special Cases

**Hatching**: Classify pattern visually, extract boundary as polygon, tag with hatch pattern name. DXF HATCH entity with pattern — never trace individual hatch lines.

**Text**: MLLM reads directly from gridded view or OCR via Tesseract. Store as coordinate + string + height + rotation.

**Tree Symbols**: Detect circle-with-crosshairs pattern, extract center + radius, insert as BLOCK reference in DXF.

**Parking Stalls**: Hough line transform on preprocessed tile more reliable than agent vision for parallel equidistant lines.

-----

## 6. Project Structure

```
cva-pipeline/
├── AGENTS.md                        # → symlinked as CLAUDE.md
├── .claude/
│   ├── settings.json                # Hooks configuration
│   ├── hooks/
│   │   ├── cva-session-start.sh
│   │   ├── cva-pre-compact.sh
│   │   └── cva-session-end.sh
│   ├── commands/
│   │   ├── vectorize.md             # /vectorize slash command
│   │   ├── validate.md              # /validate slash command
│   │   └── calibrate.md             # /calibrate slash command
│   ├── skills/
│   │   ├── grid-overlay/SKILL.md    # Multi-scale grid generation
│   │   ├── extract/SKILL.md         # Element extraction loop
│   │   ├── duckdb-spatial/SKILL.md  # DuckDB queries + validation
│   │   └── qcad-bridge/SKILL.md     # QCAD JS API integration
│   └── projects/cva/memory/
│       ├── MEMORY.md                # Auto-maintained session index
│       ├── calibration.md           # Scale methodology details
│       ├── debugging.md             # Extraction troubleshooting
│       └── qcad-api.md              # QCAD JavaScript patterns
│
├── scripts/
│   ├── grid/
│   │   └── overlay.py               # create_gridded_view()
│   ├── extract/
│   │   ├── fit_geometry.py          # Rectangle, arc, spline fitting
│   │   └── classify.py              # Element type classification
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
│   │   ├── generate_dxf.py          # DuckDB geom_ft → ezdxf
│   │   └── render_comparison.py     # Overlay + DXF→PNG comparison
│   └── qcad/
│       ├── validate.js              # QCAD JS API validation
│       └── export_png.js            # QCAD headless PNG render
│
├── input/                           # Source raster images
├── working/
│   ├── session.duckdb               # Active session database
│   ├── handover.md                  # Last session's handover
│   ├── grids/                       # Generated gridded views
│   └── overlays/                    # Validation overlay images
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

## 7. Technology Stack

|Component          |Technology                |Role                                                    |Confidence|
|-------------------|--------------------------|--------------------------------------------------------|----------|
|Agent harness      |Claude Code               |Reads AGENTS.md, executes pipeline, inline image viewing|90%       |
|Working memory     |DuckDB + spatial extension|Spatial database, reasoning store, session state        |90%       |
|Grid system        |OpenCV + NumPy            |Generate multi-scale coordinate overlays                |95%       |
|Geometry fitting   |SciPy + Shapely           |Deterministic rectangle/arc/spline fitting              |85%       |
|Scale transform    |DuckDB ST_Affine          |Pixel → real-world coordinate conversion                |90%       |
|Spatial validation |DuckDB SQL                |Topology, dimension, and relationship checks            |90%       |
|DXF generation     |ezdxf                     |DuckDB geom_ft → production DXF                         |85%       |
|DXF rendering      |QCAD headless             |DXF → PNG for comparison                                |85%       |
|Live editing       |QCAD JavaScript API       |Human-agent collaboration in GUI                        |80%       |
|Session persistence|Claude Code Hooks         |Deterministic saves at lifecycle boundaries             |90%       |
|Project knowledge  |CLAUDE.md + MEMORY.md     |Domain conventions, patterns, calibration data          |90%       |
|Long-term memory   |MemVid v2 (.mv2)          |Full session archives, semantic search, replay          |80%       |
|Version control    |CommitReel (.tape.mv2)    |Time-travel checkpoints, blame analysis                 |80%       |
|Preprocessing      |OpenCV                    |Thresholding, skeletonization, Hough transform          |80%       |
|Validation vision  |Gemini 3 Flash (optional) |Agentic vision for complex validation loops             |75%       |

-----

## 8. What to Build First

**Proof of concept: 300 lines of Python.**

Generate multi-scale gridded views of L1.1. Have Claude Code extract just the two building footprints as DuckDB-stored geometries with right-angle constraints. Validate with pixel overlay. If corners land within ±5px of ground truth, the approach works. If not, adjust grid density or extraction prompting before building anything else.

Specifically:

1. `scripts/grid/overlay.py` — grid generation (50 lines)
1. `scripts/spatial/init_duckdb.py` — schema + math functions (100 lines)
1. `scripts/extract/fit_geometry.py` — rectangle fitting (60 lines)
1. `scripts/output/render_comparison.py` — overlay validation (40 lines)
1. One Claude Code session: “Look at these gridded views and extract the building corners”

Total: ~250 lines of infrastructure. Everything else extends from this foundation.

**Confidence in full architecture: 85%.**

The 15% risk remains in extraction accuracy — can the agent pick precise enough coordinates from gridded views. But this architecture ensures we *measure* the error precisely (in feet, via DuckDB), *remember* what worked (via MemVid), *never lose progress* (via hooks and CommitReel), and *validate systematically* (via spatial SQL). Every failure becomes data that improves the next attempt.

-----

*CVA Architecture v1.0 — February 2026*
*Jared + Claude — for the landscape architecture profession*
