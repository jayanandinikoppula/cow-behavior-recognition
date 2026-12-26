import cv2
import numpy as np
import pandas as pd
from config import KEYPOINT_NAMES

# 18-keypoint baseline side-profile coordinates (x, y) on a 640x380 canvas
_BASE_COW_POSE = np.array(
    [
        [155.0, 145.0],  # 0: head
        [215.0, 130.0],  # 1: neck
        [255.0, 125.0],  # 2: vertebral_head
        [435.0, 132.0],  # 3: vertebral_tail
        [250.0, 195.0],  # 4: front_left_leg
        [248.0, 260.0],  # 5: front_left_knee
        [246.0, 325.0],  # 6: front_left_hoof
        [268.0, 198.0],  # 7: front_right_leg
        [266.0, 262.0],  # 8: front_right_knee
        [264.0, 325.0],  # 9: front_right_hoof
        [415.0, 196.0],  # 10: hind_left_leg
        [412.0, 260.0],  # 11: hind_left_knee
        [410.0, 325.0],  # 12: hind_left_hoof (also supports index 13 lookup if needed)
        [432.0, 198.0],  # 13: hind_right_leg / left-right gait reference
        [430.0, 262.0],  # 14: hind_right_knee
        [428.0, 325.0],  # 15: hind_right_hoof
        [455.0, 150.0],  # 16: tail_head
        [485.0, 225.0],  # 17: tail_tail
    ],
    dtype=float,
)

# Connections grouped by the 5 functional regions:
# (start_idx, end_idx, BGR_color)
_SKELETON_EDGES = [
    # Head-neck (Cyan)
    (0, 1, (255, 220, 60)),
    (1, 2, (255, 220, 60)),
    # Trunk / spine & tail_head (Yellow / Magenta)
    (2, 3, (40, 220, 255)),
    (3, 16, (255, 80, 220)),
    (16, 17, (255, 80, 220)),
    # Forelimbs (Green)
    (2, 4, (80, 220, 100)),
    (4, 5, (80, 220, 100)),
    (5, 6, (80, 220, 100)),
    (2, 7, (60, 190, 80)),
    (7, 8, (60, 190, 80)),
    (8, 9, (60, 190, 80)),
    # Hindlimbs (Orange)
    (3, 10, (60, 150, 255)),
    (10, 11, (60, 150, 255)),
    (11, 12, (60, 150, 255)),
    (3, 13, (40, 130, 240)),
    (13, 14, (40, 130, 240)),
    (14, 15, (40, 130, 240)),
]


def parse_deeplabcut_csv(csv_file):
    """
    Parses a standard 3-header-row DeepLabCut CSV (scorer, bodyparts, coords)
    and returns (coords, confidences) with shapes (N, 18, 2) and (N, 18).
    """
    df = pd.read_csv(csv_file, header=[0, 1, 2], index_col=0)
    num_frames = len(df)
    num_kpts = len(KEYPOINT_NAMES)

    # Map available bodyparts from level 1 of the MultiIndex columns
    available_bps = list(df.columns.get_level_values(1).unique())

    # Fallback base pose if any keypoint is missing
    base = np.resize(_BASE_COW_POSE, (num_kpts, 2))
    coords = np.broadcast_to(base, (num_frames, num_kpts, 2)).copy()
    confs = np.full((num_frames, num_kpts), 0.92, dtype=float)

    for idx, bp in enumerate(KEYPOINT_NAMES):
        bp_match = bp if bp in available_bps else (
            available_bps[idx] if idx < len(available_bps) else None
        )
        if bp_match is not None:
            sub = df.xs(bp_match, level=1, axis=1)
            if "x" in sub.columns:
                coords[:, idx, 0] = pd.to_numeric(sub["x"], errors="coerce").ffill().bfill().fillna(base[idx, 0]).to_numpy()
            if "y" in sub.columns:
                coords[:, idx, 1] = pd.to_numeric(sub["y"], errors="coerce").ffill().bfill().fillna(base[idx, 1]).to_numpy()
            if "likelihood" in sub.columns:
                confs[:, idx] = pd.to_numeric(sub["likelihood"], errors="coerce").fillna(0.85).to_numpy()

    return coords, confs


def generate_demo_cow_sequence(scenario="Lame Cow (LS >= 2)", num_frames=180):
    """
    Generates realistic synthetic 18-keypoint trajectories and confidence scores
    for Healthy, Lame, or Feeding Anomaly cow scenarios.
    """
    num_kpts = len(KEYPOINT_NAMES)
    base = np.resize(_BASE_COW_POSE, (num_kpts, 2))
    coords = np.broadcast_to(base, (num_frames, num_kpts, 2)).copy()
    confs = np.full((num_frames, num_kpts), 0.94, dtype=float)

    rng = np.random.default_rng(42)
    t = np.arange(num_frames, dtype=float)
    phase = 2.0 * np.pi * (t / 28.0)  # ~1.07 Hz at 30 FPS

    scen_lower = str(scenario).lower()
    is_healthy = "healthy" in scen_lower
    is_feeding = "feeding" in scen_lower

    if is_healthy:
        left_wave = 16.0 * np.sin(phase)
        right_wave = 16.0 * np.sin(phase + np.pi)
        spine_arch = 2.0 * np.sin(phase)
    elif is_feeding:
        left_wave = 4.0 * np.sin(phase * 0.5)
        right_wave = 4.0 * np.sin(phase * 0.5 + np.pi)
        spine_arch = 3.0
        # Lower head below neck to simulate feeding posture
        coords[:, 0, 1] = base[1, 1] + 38.0 + 4.0 * np.sin(phase * 0.3)
        coords[:, 0, 0] = base[0, 0] - 25.0
    else:
        # Lame cow: asymmetric limb excursion and hunched spine
        left_wave = 26.0 * np.sin(phase)
        right_wave = 11.0 * np.sin(phase + np.pi + 0.45)
        spine_arch = 14.0 + 4.0 * np.abs(np.sin(phase))

    # Apply spine curvature adjustment to mid-back / tail_head
    coords[:, 2, 1] -= 0.4 * spine_arch
    coords[:, 3, 1] -= 0.7 * spine_arch

    # Apply limb & hoof motion across forelimbs (4..9) and hindlimbs (10..15)
    for k in range(4, min(16, num_kpts)):
        scale = 0.45 if k in (4, 7, 10, 13) else (0.75 if k in (5, 8, 11, 14) else 1.0)
        wave = left_wave if k % 2 == 0 else right_wave
        coords[:, k, 1] += scale * wave
        coords[:, k, 0] += 0.35 * scale * np.cos(phase if k % 2 == 0 else phase + np.pi)

    # Tail sway
    if num_kpts > 17:
        coords[:, 17, 0] += 6.0 * np.sin(phase)
        coords[:, 17, 1] += 8.0 * np.cos(phase)

    noise = rng.normal(0.0, 1.5, size=coords.shape)
    coords += noise
    confs = np.clip(0.93 + rng.normal(0.0, 0.03, size=confs.shape), 0.65, 0.99)

    return coords, confs


def render_skeleton_frame(
    frame_coords,
    behavior_label="Walking",
    risk_score=0.0,
    frame_idx=0,
    background_rgb=None,
):
    """
    Renders the 5-region functional skeleton overlay on either a provided video frame
    or a clean dark barn diagnostic canvas, returning an RGB image array.
    """
    if background_rgb is not None:
        canvas = cv2.resize(background_rgb.copy(), (640, 380))
        canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    else:
        canvas = np.zeros((380, 640, 3), dtype=np.uint8)
        canvas[:, :] = (24, 28, 36)
        # Subtle ground reference line
        cv2.line(canvas, (40, 335), (600, 335), (65, 75, 90), 2)

    pts = np.asarray(frame_coords, dtype=float)
    num_pts = len(pts)

    # Draw bones
    for i, j, color in _SKELETON_EDGES:
        if i < num_pts and j < num_pts:
            p1 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
            p2 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
            cv2.line(canvas, p1, p2, color, 3, lineType=cv2.LINE_AA)

    # Draw keypoint joints
    for idx in range(num_pts):
        pt = (int(round(pts[idx, 0])), int(round(pts[idx, 1])))
        cv2.circle(canvas, pt, 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, pt, 3, (30, 30, 30), -1, lineType=cv2.LINE_AA)

    # Top status badge
    badge_color = (0, 70, 220) if risk_score >= 0.65 else ((0, 180, 230) if risk_score >= 0.30 else (60, 190, 80))
    cv2.rectangle(canvas, (12, 10), (350, 42), badge_color, -1)
    cv2.putText(
        canvas,
        f"Frame {frame_idx + 1} | {behavior_label} | Risk: {risk_score:.2f}",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)