import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import time

st.set_page_config(
    page_title="Cognitive Twin — Mission Control",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');
html, body, [class*="css"] {
    font-family: 'Share Tech Mono', monospace !important;
    background: #05060f !important;
    color: #c8ccdd !important;
}
.stApp { background: #05060f !important; }
section[data-testid="stSidebar"] { display: none; }
div[data-testid="stToolbar"] { display: none; }
.block-container { padding: 0.8rem 1rem !important; }
div[data-testid="column"] { padding: 0 5px !important; }

.ct-header {
    text-align: center; padding: 10px 0 8px 0;
    border-bottom: 1px solid #0d1117; margin-bottom: 12px;
}
.ct-title { font-size: 1.6rem; letter-spacing: 6px; color: #e0e4ff; font-weight: 400; }
.ct-sub   { font-size: 0.6rem; color: #334455; letter-spacing: 3px; margin-top: 2px; }

.mcard {
    background: #0a0d14; border: 1px solid #151a25;
    border-radius: 6px; padding: 10px 12px; text-align: center; height: 80px;
}
.mcard-label { font-size: 0.58rem; color: #334455; letter-spacing: 1.5px; text-transform: uppercase; }
.mcard-val   { font-size: 1.5rem; font-weight: 400; margin-top: 2px; line-height: 1; }
.mcard-sub   { font-size: 0.58rem; color: #334455; margin-top: 3px; }

.alert-banner {
    padding: 8px 14px; border-radius: 4px; margin-bottom: 10px;
    font-size: 0.72rem; letter-spacing: 1px; border-left: 3px solid;
}
.alert-crit { background: #120008; border-color: #ff0055; color: #ff4488; }
.alert-high { background: #120600; border-color: #ef4444; color: #f87171; }
.alert-med  { background: #110e00; border-color: #f59e0b; color: #fbbf24; }
.alert-ok   { background: #001210; border-color: #10b981; color: #34d399; }

.sec-hdr {
    font-size: 0.58rem; color: #223344; letter-spacing: 2.5px;
    text-transform: uppercase; border-bottom: 1px solid #0d1117;
    padding-bottom: 5px; margin-bottom: 8px;
}

.hap-card {
    background: #0a0d14; border: 1px solid #151a25;
    border-radius: 5px; padding: 8px 12px; margin-bottom: 6px;
}
.hap-type { font-size: 0.58rem; color: #334455; letter-spacing: 1px; text-transform: uppercase; }
.hap-pat  { font-size: 0.95rem; color: #7c3aed; margin: 3px 0; letter-spacing: 3px; }
.hap-desc { font-size: 0.62rem; color: #556677; }

.dsp-row {
    display: flex; justify-content: space-between;
    padding: 5px 10px; background: #0a0d14;
    border: 1px solid #151a25; border-radius: 3px; margin-bottom: 4px;
    font-size: 0.65rem;
}
.dsp-key  { color: #334455; }
.dsp-val  { color: #06b6d4; }
.dsp-pass { color: #10b981; }

.log-row {
    display: flex; gap: 8px; padding: 5px 8px;
    background: #0a0d14; border: 1px solid #151a25;
    border-radius: 3px; margin-bottom: 3px;
    font-size: 0.62rem; align-items: center;
}

.prog-wrap { background: #0a0d14; border-radius: 3px; height: 5px;
             overflow: hidden; border: 1px solid #151a25; margin: 2px 0 6px 0; }
.prog-bar  { height: 100%; border-radius: 3px; }

.women-card {
    background: #0a0d14; border: 1px solid #151a25;
    border-radius: 5px; padding: 10px 12px; margin-bottom: 6px;
    font-size: 0.65rem; line-height: 1.8; color: #8b8fa8;
}
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────
def init():
    defs = {
        "t": 0, "running": False, "probs": [],
        "log": [], "windows": 0, "taps": 0, "max_p": 0.0,
        "subject_idx": 0, "severity": 0.72, "threshold": 0.55,
        "axis": "all_axes", "task": "valve_operation",
        "mission_day": 3, "session": 2, "phase": 1,
        "imu_roll": 0.0, "imu_pitch": 0.0, "imu_yaw": 0.0,
        "action_delta": 0.0, "fatigue": 0.10,
        "visual_conf": 0.0, "heart_rate": 72.0, "blink_rate": 15.0,
        "risk_score": 0.0, "risk_level": "LOW",
        "alert_msg": "● NOMINAL — MONITORING ACTIVE",
        "hand_x": 0.0, "hand_y": 1.4, "hand_vx": 0.0, "hand_vy": 0.0,
        "hud_col": "#10b981", "etype": -1,
    }
    for k, v in defs.items():
        if k not in st.session_state:
            st.session_state[k] = v

init()

# ── Profiles ──────────────────────────────────────────────────────
SUBJECTS = [
    {"id":"AST_000","sex":"F","crossover":0.82,"fatigue_rate":0.55,
     "axis_sens":{"none":0.04,"roll":0.22,"pitch":0.28,"yaw":0.18,
                  "roll+pitch":0.48,"pitch+yaw":0.52,"all_axes":0.73}},
    {"id":"AST_001","sex":"M","crossover":0.41,"fatigue_rate":0.30,
     "axis_sens":{"none":0.03,"roll":0.15,"pitch":0.19,"yaw":0.25,
                  "roll+pitch":0.38,"pitch+yaw":0.44,"all_axes":0.66}},
    {"id":"AST_002","sex":"F","crossover":0.91,"fatigue_rate":0.72,
     "axis_sens":{"none":0.05,"roll":0.30,"pitch":0.25,"yaw":0.20,
                  "roll+pitch":0.55,"pitch+yaw":0.50,"all_axes":0.79}},
    {"id":"AST_003","sex":"M","crossover":0.35,"fatigue_rate":0.45,
     "axis_sens":{"none":0.04,"roll":0.18,"pitch":0.22,"yaw":0.28,
                  "roll+pitch":0.40,"pitch+yaw":0.46,"all_axes":0.64}},
    {"id":"AST_004","sex":"F","crossover":0.76,"fatigue_rate":0.63,
     "axis_sens":{"none":0.04,"roll":0.26,"pitch":0.32,"yaw":0.22,
                  "roll+pitch":0.51,"pitch+yaw":0.55,"all_axes":0.75}},
]

AXES  = ["none","roll","pitch","yaw","roll+pitch","pitch+yaw","all_axes"]
TASKS = ["valve_operation","robotic_arm","corridor_nav",
         "panel_switch","emergency_seal","docking_assist"]
HAPTIC = {
    0: ("▮▮ ▮▮ ▮▮▮▮▮", "short·short·LONG",  "Check grip reference before reaching"),
    1: ("▮▮ ▮▮ ▮▮",    "short·short·short", "Verify step sequence before proceeding"),
    2: ("▮▮▮▮▮ ▮▮",    "LONG·short",        "Adjust grip force and motor output"),
}
TASK_COLORS = {
    "valve_operation": "#00bfff", "robotic_arm":    "#ff3333",
    "corridor_nav":    "#00ff88", "panel_switch":   "#ffdd00",
    "emergency_seal":  "#ff2200", "docking_assist": "#aa88ff",
}

# ── Physics simulation ────────────────────────────────────────────
def physics_tick():
    """
    Simulate microgravity hand physics:
    - No gravity snap — slow drift with momentum
    - Disorientation biases velocity toward wrong target
    - Noise scales with severity and axis corruption
    """
    s    = st.session_state
    prof = SUBJECTS[s.subject_idx]
    sev  = s.severity
    ax   = s.axis
    risk = s.risk_score

    # True correct target per task
    TRUE_TARGETS = {
        "valve_operation": ( 0.65, 1.55),
        "robotic_arm"    : (-0.65, 1.55),
        "corridor_nav"   : ( 0.00, 1.70),
        "panel_switch"   : (-0.65, 1.40),
        "emergency_seal" : ( 0.65, 1.40),
        "docking_assist" : ( 0.00, 1.55),
    }
    WRONG_TARGETS = {
        "valve_operation": ( 0.00, 1.55),
        "robotic_arm"    : ( 0.65, 1.55),
        "corridor_nav"   : (-0.65, 1.40),
        "panel_switch"   : ( 0.65, 1.55),
        "emergency_seal" : (-0.65, 1.55),
        "docking_assist" : ( 0.65, 1.40),
    }

    tx, ty = TRUE_TARGETS[s.task]
    wx, wy = WRONG_TARGETS[s.task]

    # Blend between correct and wrong target based on risk
    blend = min(1.0, risk * 1.4)
    target_x = tx * (1 - blend) + wx * blend
    target_y = ty * (1 - blend) + wy * blend

    # Microgravity noise — axis-specific oscillation
    t = s.t
    noise_x = np.sin(t * 0.13) * 0.006 * sev
    noise_y = np.cos(t * 0.17) * 0.004 * sev

    if "roll"  in ax: noise_x += np.sin(t * 0.22) * 0.008 * sev
    if "pitch" in ax: noise_y += np.cos(t * 0.19) * 0.008 * sev
    if "yaw"   in ax: noise_x += np.sin(t * 0.11) * 0.005 * sev

    # Momentum-based movement — no snapping
    # Force toward blended target + microgravity float
    force_x = (target_x - s.hand_x) * 0.06
    force_y = (target_y - s.hand_y) * 0.06

    # Damping (microgravity — less damping than Earth)
    damping = 0.88

    s.hand_vx = (s.hand_vx + force_x + noise_x) * damping
    s.hand_vy = (s.hand_vy + force_y + noise_y) * damping

    # Clamp velocity
    s.hand_vx = float(np.clip(s.hand_vx, -0.05, 0.05))
    s.hand_vy = float(np.clip(s.hand_vy, -0.04, 0.04))

    s.hand_x = float(np.clip(s.hand_x + s.hand_vx, -1.2, 1.2))
    s.hand_y = float(np.clip(s.hand_y + s.hand_vy, 1.1, 2.0))

    # Action delta = distance from hand to TRUE correct target
    dx = s.hand_x - tx
    dy = s.hand_y - ty
    s.action_delta = round(float(min(1.0, np.sqrt(dx*dx + dy*dy) / 1.5)), 4)


# ── LSTM risk tick ────────────────────────────────────────────────
def lstm_tick():
    s    = st.session_state
    prof = SUBJECTS[s.subject_idx]
    sev  = s.severity
    ax   = s.axis
    t    = s.t

    # IMU — axis-specific, smooth not random
    br = np.sin(t * 0.18) * 2.0 * sev
    bp = np.sin(t * 0.25) * 2.5 * sev
    by = np.sin(t * 0.10) * 15  * sev

    noise_scale = 0.15
    imu_map = {
        "none"       : (np.random.normal(0,0.06), np.random.normal(0,0.06), np.random.normal(0,0.2)),
        "roll"       : (br + np.random.normal(0,noise_scale), np.random.normal(0,0.08), np.random.normal(0,0.2)),
        "pitch"      : (np.random.normal(0,0.08), bp + np.random.normal(0,noise_scale), np.random.normal(0,0.2)),
        "yaw"        : (np.random.normal(0,0.08), np.random.normal(0,0.08), by + np.random.normal(0,0.3)),
        "roll+pitch" : (br + np.random.normal(0,noise_scale), bp + np.random.normal(0,noise_scale), np.random.normal(0,0.2)),
        "pitch+yaw"  : (np.random.normal(0,0.08), bp + np.random.normal(0,noise_scale), by + np.random.normal(0,0.3)),
        "all_axes"   : (br + np.random.normal(0,noise_scale), bp + np.random.normal(0,noise_scale), by + np.random.normal(0,0.4)),
    }
    ir, ip, iy = imu_map.get(ax, imu_map["none"])
    s.imu_roll  = round(float(ir), 4)
    s.imu_pitch = round(float(ip), 4)
    s.imu_yaw   = round(float(iy), 4)

    # Visual conflict
    base_vc = {"none":0.05,"roll":0.30,"pitch":0.30,"yaw":0.25,
               "roll+pitch":0.55,"pitch+yaw":0.55,"all_axes":0.80}.get(ax, 0.1)
    vc = float(np.clip(base_vc * sev + prof["crossover"] * 0.2
                       + np.random.normal(0, 0.05), 0, 1))
    s.visual_conf = round(vc, 4)

    # Fatigue
    fatigue = float(min(1.0,
        s.mission_day * 0.02 + s.phase * 0.05
        + prof["fatigue_rate"] * 0.1 + s.windows * 0.0008))
    s.fatigue = round(fatigue, 4)

    # Physio
    s.heart_rate = round(float(np.clip(72 + sev*20 + np.random.normal(0,4), 55, 175)), 1)
    s.blink_rate = round(float(np.clip(15 - fatigue*5 + np.random.normal(0,1), 5, 28)), 1)

    # LSTM risk score
    axis_sens = prof["axis_sens"].get(ax, 0.1)
    risk = float(np.clip(
        axis_sens          * sev     * 0.40 +
        vc                           * 0.25 +
        s.action_delta               * 0.20 +
        fatigue                      * 0.10 +
        prof["crossover"]            * 0.05 +
        np.random.normal(0, 0.025),
        0, 1
    ))
    s.risk_score = round(risk, 4)

    # Risk level
    if   risk >= 0.80: lvl, col = "CRITICAL", "#ff0055"
    elif risk >= 0.65: lvl, col = "HIGH",     "#ef4444"
    elif risk >= 0.45: lvl, col = "MEDIUM",   "#f59e0b"
    else:              lvl, col = "LOW",       "#10b981"
    s.risk_level = lvl
    s.hud_col    = col

    # Haptic type
    ad = s.action_delta
    etype = -1
    if risk >= s.threshold:
        etype = 0 if ad > 0.6 else (1 if s.phase >= 3 else 2)
    s.etype = etype

    # Alert
    if   lvl == "CRITICAL": s.alert_msg = f"⚠ CRITICAL — CONFIDENT WRONGNESS DETECTED · HAPTIC {HAPTIC[etype][0] if etype>=0 else ''}"
    elif lvl == "HIGH"     : s.alert_msg = f"⚡ HIGH RISK — {HAPTIC[etype][0]+' · '+HAPTIC[etype][2] if etype>=0 else 'ELEVATED'}"
    elif lvl == "MEDIUM"   : s.alert_msg = "△ MEDIUM — DRIFT PATTERN DETECTED · MONITOR CLOSELY"
    else                   : s.alert_msg = "● NOMINAL — MONITORING ACTIVE · NO INTERVENTION NEEDED"

    # Log
    s.windows += 1
    s.taps    += (1 if etype >= 0 else 0)
    s.max_p    = max(s.max_p, risk)
    s.probs    = (s.probs + [risk])[-60:]
    s.log      = ([{
        "t": s.windows * 300, "p": risk,
        "lvl": lvl, "tap": etype >= 0, "et": etype
    }] + s.log)[:20]
    s.t += 1


# ── Build VR HTML ─────────────────────────────────────────────────
def build_vr():
    s    = st.session_state
    prof = SUBJECTS[s.subject_idx]
    risk = s.risk_score
    lvl  = s.risk_level
    col  = s.hud_col
    ir   = s.imu_roll
    ip   = s.imu_pitch
    iy   = s.imu_yaw
    hx   = round(s.hand_x, 4)
    hy   = round(s.hand_y, 4)
    hz   = -0.9
    tc   = TASK_COLORS.get(s.task, "#00bfff")
    et   = s.etype

    # Only flash visor when HIGH or CRITICAL
    visor_flash = str(risk >= 0.65).lower()

    # Point light intensity scales with risk — no blinking, smooth color change only
    light_intensity = round(0.4 + risk * 0.8, 2)

    haptic_text = (HAPTIC[et][0] + "  " + HAPTIC[et][2]) if et >= 0 else "NOMINAL — NO INTERVENTION"
    haptic_color = "#a78bfa" if et >= 0 else "#223344"

    # Risk bar width
    risk_pct = int(risk * 100)

    html = f"""<!DOCTYPE html>
<html>
<head>
<title>CT VR</title>
<script src="https://aframe.io/releases/1.5.0/aframe.min.js"></script>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:#010108; overflow:hidden; font-family:'Courier New',monospace; }}

  /* ── TOP HUD BAR ── */
  #topbar {{
    position:absolute; top:0; left:0; right:0;
    padding:8px 16px;
    background:rgba(2,4,12,0.88);
    border-bottom:1px solid {col}44;
    display:flex; align-items:center; justify-content:space-between;
    z-index:100; pointer-events:none;
  }}
  .tb-left  {{ display:flex; flex-direction:column; gap:2px; }}
  .tb-mid   {{ display:flex; flex-direction:column; align-items:center; gap:2px; }}
  .tb-right {{ display:flex; flex-direction:column; align-items:flex-end; gap:2px; }}
  .tb-title {{ font-size:11px; color:{col}; letter-spacing:3px; }}
  .tb-sub   {{ font-size:9px;  color:#334455; letter-spacing:1px; }}
  .tb-val   {{ font-size:10px; color:#e0e4ff; }}
  .tb-key   {{ font-size:9px;  color:#334455; }}

  /* ── RISK PANEL (right side) ── */
  #risk-panel {{
    position:absolute; top:52px; right:14px;
    background:rgba(2,4,12,0.90);
    border:1px solid {col};
    border-radius:6px; padding:12px 16px;
    z-index:100; pointer-events:none;
    min-width:180px;
    box-shadow: 0 0 {'20px '+col+'55' if risk>=0.65 else '0px transparent'};
  }}
  .rp-label {{ font-size:9px; color:#334455; letter-spacing:2px; text-transform:uppercase; }}
  .rp-score {{ font-size:32px; color:{col}; line-height:1; margin:4px 0; }}
  .rp-level {{ font-size:11px; color:{col}; letter-spacing:3px; }}
  .rp-bar-wrap {{ background:#0d1117; border-radius:2px; height:4px; margin-top:8px; overflow:hidden; }}
  .rp-bar {{ height:4px; background:{col}; width:{risk_pct}%; border-radius:2px; }}
  .rp-haptic {{ margin-top:10px; border-top:1px solid #0d1117; padding-top:8px; }}
  .rp-hap-label {{ font-size:8px; color:#334455; letter-spacing:1px; }}
  .rp-hap-pat   {{ font-size:13px; color:#7c3aed; margin:2px 0; letter-spacing:3px; }}
  .rp-hap-desc  {{ font-size:9px; color:{haptic_color}; }}

  /* ── ALERT STRIP ── */
  #alert-strip {{
    position:absolute; bottom:0; left:0; right:0;
    padding:7px 16px;
    background:rgba(2,4,12,0.88);
    border-top:1px solid {col}44;
    z-index:100; pointer-events:none;
    display:flex; align-items:center; gap:12px;
  }}
  .as-dot  {{ width:7px; height:7px; border-radius:50%;
              background:{col};
              {'animation:blink 0.5s infinite alternate;' if risk>=0.65 else ''} }}
  .as-text {{ font-size:10px; color:{col}; letter-spacing:1px; flex:1; }}
  .as-imu  {{ font-size:9px; color:#334455; }}
  @keyframes blink {{ from{{opacity:1}} to{{opacity:0.2}} }}

  /* ── VISOR OVERLAY (only high/critical) ── */
  #visor-overlay {{
    position:absolute; top:46px; left:0; right:0; bottom:32px;
    z-index:50; pointer-events:none;
    border: {'2px solid '+col+'88' if risk>=0.65 else '1px solid #0d111700'};
    border-radius:0;
    {'animation: vib 0.12s infinite alternate;' if risk>=0.80 else ''}
  }}
  @keyframes vib {{ from{{border-color:{col}44}} to{{border-color:{col}cc}} }}
</style>
</head>
<body>

<!-- TOP BAR -->
<div id="topbar">
  <div class="tb-left">
    <span class="tb-title">◈ COGNITIVE TWIN · MISSION CONTROL</span>
    <span class="tb-sub">HEXAGON DSP · INT8 · 1.7ms · ON-DEVICE INFERENCE</span>
  </div>
  <div class="tb-mid">
    <span class="tb-val">{prof['id']} · SEX:{prof['sex']} · DAY:{s.mission_day} · S{s.session:02d} · PH{s.phase}</span>
    <span class="tb-sub">{s.task.upper().replace('_',' ')} · AXIS: {s.axis.upper()}</span>
  </div>
  <div class="tb-right">
    <span class="tb-val">WIN:{s.windows} · TAPS:{s.taps}</span>
    <span class="tb-sub">AD:{s.action_delta:.3f} · VC:{s.visual_conf:.3f} · FAT:{s.fatigue:.3f}</span>
  </div>
</div>

<!-- RISK PANEL -->
<div id="risk-panel">
  <div class="rp-label">LSTM RISK SCORE</div>
  <div class="rp-score">{risk:.3f}</div>
  <div class="rp-level">{lvl}</div>
  <div class="rp-bar-wrap"><div class="rp-bar"></div></div>
  <div class="rp-haptic">
    <div class="rp-hap-label">HAPTIC STATUS</div>
    <div class="rp-hap-pat">{'▮▮ ▮▮ ▮▮▮▮▮' if et==0 else '▮▮ ▮▮ ▮▮' if et==1 else '▮▮▮▮▮ ▮▮' if et==2 else '· · ·'}</div>
    <div class="rp-hap-desc">{haptic_text}</div>
  </div>
</div>

<!-- VISOR OVERLAY (risk indicator frame) -->
<div id="visor-overlay"></div>

<!-- ALERT STRIP -->
<div id="alert-strip">
  <div class="as-dot"></div>
  <span class="as-text">{s.alert_msg}</span>
  <span class="as-imu">IMU R:{ir:.2f} P:{ip:.2f} Y:{iy:.2f} · HR:{s.heart_rate:.0f}bpm · BLK:{s.blink_rate:.1f}/min</span>
</div>

<!-- A-FRAME VR SCENE -->
<a-scene
  embedded
  style="position:absolute;top:42px;left:0;right:0;bottom:30px;"
  vr-mode-ui="enabled:false"
  renderer="antialias:true;colorManagement:false"
  loading-screen="enabled:false">

  <!-- Space env — rotates ONLY with IMU values, smoothly -->
  <a-entity id="spaceEnv"
    rotation="{round(ip*0.3,3)} {round(iy*0.2,3)} {round(ir*0.5,3)}">

    <a-sky color="#010108"></a-sky>

    <!-- Stars — static, no animation -->
    <a-sphere position="12 15 -45"   radius="0.12" material="color:#ffffff;shader:flat"></a-sphere>
    <a-sphere position="-25 8 -55"   radius="0.18" material="color:#ffffff;shader:flat"></a-sphere>
    <a-sphere position="5 -18 -40"   radius="0.09" material="color:#ffffff;shader:flat"></a-sphere>
    <a-sphere position="18 -5 -60"   radius="0.22" material="color:#00ffff;shader:flat"></a-sphere>
    <a-sphere position="-10 22 -50"  radius="0.14" material="color:#ffffff;shader:flat"></a-sphere>
    <a-sphere position="30 10 -70"   radius="0.20" material="color:#ffeecc;shader:flat"></a-sphere>
    <a-sphere position="-18 -12 -45" radius="0.11" material="color:#ffffff;shader:flat"></a-sphere>
    <a-sphere position="8 28 -55"    radius="0.16" material="color:#ccddff;shader:flat"></a-sphere>
    <!-- Planet -->
    <a-sphere position="-40 20 -120" radius="8"
      material="color:#1a3a5c;shader:flat;opacity:0.55;transparent:true"></a-sphere>
  </a-entity>

  <!-- Ambient light — constant -->
  <a-light type="ambient" color="#060810" intensity="1.3"></a-light>

  <!-- Risk color light — intensity changes with risk, NO animation/blinking -->
  <a-light type="point"
    color="{col}"
    intensity="{light_intensity}"
    position="0 2.5 -1">
  </a-light>

  <!-- Secondary fill light — constant blue -->
  <a-light type="point" color="#001830" intensity="0.6" position="-2 1 -1.5"></a-light>

  <!-- ISS MODULE WALLS -->
  <a-entity id="module">
    <a-box position="0 0 -2"    width="6" height="0.08" depth="5"
      material="color:#0d1420;metalness:0.6;roughness:0.8"></a-box>
    <a-box position="0 3.1 -2"  width="6" height="0.08" depth="5"
      material="color:#0d1420;metalness:0.6;roughness:0.8"></a-box>
    <a-box position="-3 1.5 -2" width="0.08" height="3.1" depth="5"
      material="color:#121e30;metalness:0.5;roughness:0.7"></a-box>
    <a-box position="3 1.5 -2"  width="0.08" height="3.1" depth="5"
      material="color:#121e30;metalness:0.5;roughness:0.7"></a-box>
    <a-box position="0 1.5 -4.5" width="6" height="3.1" depth="0.08"
      material="color:#0f1825;metalness:0.4;roughness:0.9"></a-box>
    <!-- Ceiling pipes -->
    <a-cylinder position="-1.5 3.0 -2" radius="0.04" height="5"
      rotation="90 0 0" material="color:#1a2a40"></a-cylinder>
    <a-cylinder position="1.5 3.0 -2"  radius="0.04" height="5"
      rotation="90 0 0" material="color:#1a2a40"></a-cylinder>
  </a-entity>

  <!-- CONTROL CONSOLE -->
  <a-entity id="console" position="0 1.45 -1.52">
    <a-box width="2.6" height="1.4" depth="0.12"
      material="color:#0d1825;metalness:0.75;roughness:0.4">
      <a-plane width="2.4" height="1.25" position="0 0 0.07"
        material="color:#040a14;opacity:0.98">

        <!-- VALVE -->
        <a-entity position="0.65 0.12 0.03">
          <a-torus radius="0.09" radius-tubular="0.012"
            material="color:{'#00ff88' if s.task=='valve_operation' else '#00bfff'};emissive:{'#003322' if s.task=='valve_operation' else '#001133'}">
          </a-torus>
          <a-cylinder radius="0.02" height="0.05" rotation="90 0 0"
            material="color:#aaaaaa"></a-cylinder>
          <a-text value="O2_VALVE" align="center" position="0 -0.14 0.02"
            scale="0.12 0.12 0.12"
            color="{'#00ff88' if s.task=='valve_operation' else '#00bfff'}"></a-text>
        </a-entity>

        <!-- ARM -->
        <a-entity position="-0.65 0.12 0.03">
          <a-box width="0.18" height="0.18" depth="0.025"
            material="color:#1a2030;metalness:0.5"></a-box>
          <a-cylinder radius="0.055" height="0.04" rotation="90 0 0"
            material="color:{'#00ff88' if s.task=='robotic_arm' else '#ff3333'};emissive:{'#003322' if s.task=='robotic_arm' else '#220000'}">
          </a-cylinder>
          <a-text value="ARM_CTRL" align="center" position="0 -0.14 0.02"
            scale="0.12 0.12 0.12"
            color="{'#00ff88' if s.task=='robotic_arm' else '#ff4444'}"></a-text>
        </a-entity>

        <!-- NAV -->
        <a-entity position="0 0.38 0.03">
          <a-box width="0.22" height="0.10" depth="0.02"
            material="color:#1a2030;metalness:0.4"></a-box>
          <a-text value="NAV_CTRL" align="center" position="0 -0.10 0.02"
            scale="0.11 0.11 0.11"
            color="{'#00ff88' if s.task=='corridor_nav' else '#88ffcc'}"></a-text>
        </a-entity>

        <!-- SWITCH -->
        <a-entity position="-0.65 -0.15 0.03">
          <a-box width="0.14" height="0.14" depth="0.02"
            material="color:#222;metalness:0.6"></a-box>
          <a-cylinder radius="0.014" height="0.07" rotation="45 0 0"
            material="color:{'#00ff88' if s.task=='panel_switch' else '#ffdd00'}">
          </a-cylinder>
          <a-text value="SYS_SW" align="center" position="0 -0.12 0.02"
            scale="0.09 0.09 0.09"
            color="{'#00ff88' if s.task=='panel_switch' else '#ffdd00'}"></a-text>
        </a-entity>

        <!-- EMERGENCY -->
        <a-entity position="0.65 -0.15 0.03">
          <a-box width="0.20" height="0.20" depth="0.025"
            material="color:#3a0000;metalness:0.3"></a-box>
          <a-cylinder radius="0.07" height="0.035" rotation="90 0 0"
            material="color:{'#00ff88' if s.task=='emergency_seal' else '#ff2200'};emissive:{'#003300' if s.task=='emergency_seal' else '#220000'}">
          </a-cylinder>
          <a-text value="EMG_SEAL" align="center" position="0 -0.15 0.02"
            scale="0.09 0.09 0.09"
            color="{'#00ff88' if s.task=='emergency_seal' else '#ff4422'}"></a-text>
        </a-entity>

        <!-- DOCK -->
        <a-entity position="0 -0.15 0.03">
          <a-torus radius="0.06" radius-tubular="0.010"
            material="color:{'#00ff88' if s.task=='docking_assist' else '#aa88ff'};emissive:{'#003322' if s.task=='docking_assist' else '#220055'}">
          </a-torus>
          <a-text value="DOCK_AID" align="center" position="0 -0.12 0.02"
            scale="0.11 0.11 0.11"
            color="{'#00ff88' if s.task=='docking_assist' else '#bb99ff'}"></a-text>
        </a-entity>

      </a-plane>
    </a-box>
  </a-entity>

  <!-- CAMERA RIG — also tilts with IMU -->
  <a-entity id="cameraRig"
    rotation="{round(ip*0.12,3)} {round(iy*0.08,3)} {round(ir*0.20,3)}">
    <a-camera id="camera" position="0 1.6 0"
      look-controls="enabled:true;reverseMouseDrag:false"
      wasd-controls="enabled:false">

      <!-- IN-VISOR HUD — minimal, no animation -->
      <a-entity position="0 0 -0.6">

        <!-- Semi-transparent backing only when risk is elevated -->
        <a-plane width="1.0" height="0.14" position="0 0.44 -0.002"
          material="color:#000008;opacity:{0.70 if risk>=0.45 else 0.40};transparent:true;shader:flat">
        </a-plane>

        <a-text value="SUBJECT: {prof['id']}  SEX:{prof['sex']}  TASK: {s.task.upper().replace('_',' ')}"
          align="center" position="0 0.48 0"
          scale="0.052 0.052 0.052" color="#445566"></a-text>

        <a-text value="RISK: {risk:.4f}  |  STATUS: {lvl}"
          align="center" position="0 0.42 0"
          scale="0.060 0.060 0.060" color="{col}"></a-text>

        <!-- Alert — only shows when HIGH or CRITICAL, no animation loop -->
        <a-text value="{'⚠ DISORIENTATION DETECTED — HAPTIC ACTIVE' if risk>=0.65 else ''}"
          align="center" position="0 0.36 0"
          scale="0.055 0.055 0.055" color="#ff0055"
          visible="{visor_flash}"></a-text>

      </a-entity>
    </a-camera>
  </a-entity>

  <!-- ASTRONAUT HAND -->
  <!-- Main hand sphere — no animation, position comes from physics -->
  <a-sphere id="hand"
    position="{hx} {hy} {hz}"
    radius="0.022"
    material="color:{col};emissive:{col};emissive-intensity:0.4;shader:flat">
  </a-sphere>

  <!-- Trail — 3 fading spheres behind the hand showing momentum -->
  <a-sphere
    position="{round(hx - s.hand_vx*3, 4)} {round(hy - s.hand_vy*3, 4)} {hz}"
    radius="0.014"
    material="color:{col};shader:flat;opacity:0.40;transparent:true">
  </a-sphere>
  <a-sphere
    position="{round(hx - s.hand_vx*6, 4)} {round(hy - s.hand_vy*6, 4)} {hz}"
    radius="0.009"
    material="color:{col};shader:flat;opacity:0.20;transparent:true">
  </a-sphere>
  <a-sphere
    position="{round(hx - s.hand_vx*9, 4)} {round(hy - s.hand_vy*9, 4)} {hz}"
    radius="0.005"
    material="color:{col};shader:flat;opacity:0.08;transparent:true">
  </a-sphere>

  <!-- Target panel indicator — shows where hand SHOULD be going -->
  <a-ring
    position="{TASK_COLORS and 0.65 if s.task=='valve_operation' else (-0.65 if s.task in ['robotic_arm','panel_switch'] else 0)} {1.55 if s.task not in ['panel_switch','emergency_seal'] else 1.40} -1.48"
    radius-inner="0.06" radius-outer="0.08"
    material="color:{tc};shader:flat;opacity:0.60;transparent:true">
  </a-ring>

</a-scene>

</body>
</html>"""
    return html


# ── Render controls ───────────────────────────────────────────────
def render_controls():
    s = st.session_state
    st.markdown('<div class="sec-hdr">SIMULATION CONTROLS</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        new_idx = st.selectbox("Astronaut", range(len(SUBJECTS)),
            index=s.subject_idx,
            format_func=lambda i: f"{SUBJECTS[i]['id']} · sex={SUBJECTS[i]['sex']}")
        if new_idx != s.subject_idx:
            s.subject_idx = new_idx
            s.hand_x, s.hand_y = 0.0, 1.4
            s.hand_vx, s.hand_vy = 0.0, 0.0

        s.axis     = st.selectbox("Disorientation axis", AXES, index=AXES.index(s.axis))
        s.task     = st.selectbox("Task", TASKS, index=TASKS.index(s.task))
        s.severity = st.slider("Severity", 0.1, 1.0, float(s.severity), 0.05)

    with c2:
        s.threshold   = st.slider("Intervention threshold", 0.30, 0.90, float(s.threshold), 0.05)
        s.mission_day = st.slider("Mission day", 0, 21, int(s.mission_day))
        s.session     = st.slider("Session", 1, 8, int(s.session))
        s.phase       = st.slider("Task phase (0–4)", 0, 4, int(s.phase))

    r, stp = st.columns(2)
    with r:
        if st.button("▶ START" if not s.running else "■ STOP", use_container_width=True):
            s.running = not s.running
    with stp:
        if st.button("↺ RESET", use_container_width=True):
            s.running   = False
            s.t         = 0
            s.probs     = []
            s.log       = []
            s.windows   = 0
            s.taps      = 0
            s.max_p     = 0.0
            s.risk_score= 0.0
            s.risk_level= "LOW"
            s.alert_msg = "● NOMINAL — MONITORING ACTIVE"
            s.hand_x    = 0.0
            s.hand_y    = 1.4
            s.hand_vx   = 0.0
            s.hand_vy   = 0.0
            s.hud_col   = "#10b981"
            s.etype     = -1


# ── MAIN ──────────────────────────────────────────────────────────
def main():
    s = st.session_state

    # Run physics + LSTM tick
    if s.running:
        physics_tick()
        lstm_tick()

    risk = s.risk_score
    lvl  = s.risk_level
    col  = s.hud_col
    prof = SUBJECTS[s.subject_idx]

    # ── Header ─────────────────────────────────────────────────────
    st.markdown("""
    <div class="ct-header">
      <div class="ct-title">🛸 COGNITIVE TWIN</div>
      <div class="ct-sub">SPATIAL DISORIENTATION INTERVENTION · ISS MISSION CONTROL · QUALCOMM HEXAGON DSP</div>
    </div>""", unsafe_allow_html=True)

    # ── Alert banner ───────────────────────────────────────────────
    ac_map = {"CRITICAL":"alert-crit","HIGH":"alert-high","MEDIUM":"alert-med","LOW":"alert-ok"}
    st.markdown(f'<div class="alert-banner {ac_map[lvl]}">{s.alert_msg}</div>',
                unsafe_allow_html=True)

    # ── Top metrics ────────────────────────────────────────────────
    risk_col = {"LOW":"#10b981","MEDIUM":"#f59e0b","HIGH":"#ef4444","CRITICAL":"#ff0055"}[lvl]
    cols = st.columns(7)
    cards = [
        ("RISK SCORE",   f"{risk:.4f}",          risk_col),
        ("STATUS",       lvl,                     risk_col),
        ("ACTION Δ",     f"{s.action_delta:.4f}", "#06b6d4"),
        ("VIS CONFLICT", f"{s.visual_conf:.4f}",  "#f97316"),
        ("FATIGUE",      f"{s.fatigue:.4f}",      "#f59e0b"),
        ("WINDOWS",      str(s.windows),           "#8b8fa8"),
        ("TAPS FIRED",   str(s.taps),              "#7c3aed"),
    ]
    for i, (col_st, (lbl, val, c)) in enumerate(zip(cols, cards)):
        with col_st:
            st.markdown(f"""
            <div class="mcard">
              <div class="mcard-label">{lbl}</div>
              <div class="mcard-val" style="color:{c};">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ── Main layout: VR left (wide) | Dashboard right (narrow) ────
    vr_col, dash_col = st.columns([3, 1])

    with vr_col:
        st.markdown('<div class="sec-hdr">VR SIMULATION — ISS MODULE · MICROGRAVITY PHYSICS · REAL-TIME</div>',
                    unsafe_allow_html=True)
        html_src = build_vr()
        components.html(html_src, height=530, scrolling=False)

    with dash_col:
        # ── Real-time signal gauges ────────────────────────────────
        st.markdown('<div class="sec-hdr">REAL-TIME SIGNALS</div>', unsafe_allow_html=True)

        def bar(label, val, mn, mx, c):
            pct = max(0, min(100, (val-mn)/(mx-mn)*100))
            st.markdown(f"""
            <div style="margin-bottom:6px;">
              <div style="display:flex;justify-content:space-between;
                          font-size:0.58rem;color:#334455;margin-bottom:2px;">
                <span>{label}</span>
                <span style="color:#c8ccdd;">{val:.3f}</span>
              </div>
              <div class="prog-wrap">
                <div class="prog-bar" style="width:{pct:.1f}%;background:{c};"></div>
              </div>
            </div>""", unsafe_allow_html=True)

        bar("IMU ROLL",     abs(s.imu_roll),   0, 4,    "#06b6d4")
        bar("IMU PITCH",    abs(s.imu_pitch),  0, 4,    "#7c3aed")
        bar("IMU YAW",      abs(s.imu_yaw),    0, 15,   "#f97316")
        bar("ACTION DELTA", s.action_delta,    0, 1,    risk_col)
        bar("VIS CONFLICT", s.visual_conf,     0, 1,    "#ef4444")
        bar("FATIGUE",      s.fatigue,         0, 1,    "#f59e0b")
        bar("HEART RATE",   s.heart_rate,      55,175,  "#10b981")
        bar("BLINK RATE",   s.blink_rate,      5, 28,   "#8b8fa8")

        # ── Haptic patterns ────────────────────────────────────────
        st.markdown('<div class="sec-hdr" style="margin-top:10px;">HAPTIC PATTERNS</div>',
                    unsafe_allow_html=True)
        et = s.etype
        for i, (pat, rhythm, desc) in HAPTIC.items():
            active = (et == i)
            bd = f"1px solid {'#7c3aed' if active else '#151a25'}"
            bg = "rgba(124,58,237,0.12)" if active else "#0a0d14"
            st.markdown(f"""
            <div class="hap-card" style="background:{bg};border:{bd};">
              <div class="hap-type">T{i} · {['DIRECTIONAL','PROCEDURAL','MOTOR'][i]}</div>
              <div class="hap-pat">{pat}</div>
              <div class="hap-desc">{rhythm}</div>
              <div class="hap-desc" style="color:{'#a78bfa' if active else '#334455'};margin-top:2px;">{desc}</div>
            </div>""", unsafe_allow_html=True)

        # ── DSP specs compact ──────────────────────────────────────
        st.markdown('<div class="sec-hdr" style="margin-top:10px;">HEXAGON DSP</div>',
                    unsafe_allow_html=True)
        for k, v, c in [
            ("Latency",  "1.7 ms",    "dsp-pass"),
            ("Budget",   "✓ <50ms",   "dsp-pass"),
            ("Quant",    "INT8",       ""),
            ("Size",     "4× smaller",""),
            ("Power",    "~10 mW",    ""),
            ("Cloud",    "0 ms",      "dsp-pass"),
            ("Sync",     "15 KB",     ""),
            ("F1 drop",  "<2% ✓",     "dsp-pass"),
        ]:
            st.markdown(f"""
            <div class="dsp-row">
              <span class="dsp-key">{k}</span>
              <span class="dsp-val {c}">{v}</span>
            </div>""", unsafe_allow_html=True)

    # ── Bottom row ─────────────────────────────────────────────────
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1.3, 1.3, 1.4])

    with b1:
        # Intervention log
        st.markdown('<div class="sec-hdr">INTERVENTION LOG</div>', unsafe_allow_html=True)
        if not s.log:
            st.markdown('<div style="font-size:0.65rem;color:#223344;padding:8px;">Start simulation...</div>',
                        unsafe_allow_html=True)
        lc_map = {"LOW":"#10b981","MEDIUM":"#f59e0b","HIGH":"#ef4444","CRITICAL":"#ff0055"}
        for entry in s.log[:10]:
            lc  = lc_map.get(entry["lvl"], "#8b8fa8")
            tap = f'<span style="color:#7c3aed;">⚡ T{entry["et"]} {HAPTIC[entry["et"]][0]}</span>' \
                  if entry["tap"] and entry["et"]>=0 \
                  else '<span style="color:#223344;">●</span>'
            st.markdown(f"""
            <div class="log-row">
              <span style="color:#223344;min-width:55px;">{entry['t']}ms</span>
              <span style="color:{lc};min-width:44px;">{entry['p']:.4f}</span>
              <span style="color:{lc};min-width:56px;font-size:0.58rem;">{entry['lvl']}</span>
              <span style="flex:1;">{tap}</span>
            </div>""", unsafe_allow_html=True)

    with b2:
        # Women + vestibular science
        st.markdown('<div class="sec-hdr">WOMEN · VESTIBULAR SCIENCE</div>', unsafe_allow_html=True)
        sex = prof["sex"]
        cross = prof["crossover"]
        st.markdown(f"""
        <div class="women-card">
          <div style="color:{'#f97316' if sex=='F' else '#06b6d4'};font-size:0.7rem;
                      margin-bottom:6px;">
            {prof['id']} · SEX: {sex} · CROSSOVER SPEED: {cross:.2f}
          </div>
          {'<div style="color:#ef4444;font-size:0.65rem;margin-bottom:6px;">NASA FINDING: Female vestibular crossover arrives faster. Inner ear overrides visual signal earlier under microgravity.</div>' if sex=='F' else ''}
          <div>Crossover is how fast the inner ear wins over the eyes when they disagree in zero-G.</div>
          <div style="margin-top:4px;">{'Female crossover = '+str(cross)+' — higher value means visual system loses sooner. Training data built on male baselines historically underestimates this.' if sex=='F' else 'Male baseline crossover = '+str(cross)+'. Population model was built on this profile.'}</div>
          <div style="margin-top:8px;border-top:1px solid #151a25;padding-top:8px;">
            <span style="color:#334455;">Population F1</span>
            <div class="prog-wrap"><div class="prog-bar" style="width:68%;background:#444;"></div></div>
            <span style="color:#7c3aed;">Personal adapter F1 (+0.08)</span>
            <div class="prog-wrap"><div class="prog-bar" style="width:76%;background:#7c3aed;"></div></div>
            <span style="color:#334455;font-size:0.6rem;">{'Female gap: 4–6% → <2% after adaptation' if sex=='F' else 'Personal adapter improves all subjects equally'}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with b3:
        # Controls
        render_controls()

    # Auto refresh
    if s.running:
        time.sleep(0.32)
        st.rerun()


main()
