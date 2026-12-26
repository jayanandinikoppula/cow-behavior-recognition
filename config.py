# Exact 18-keypoint definition from Zhao & Pei (IEEE Access, 2026)
KEYPOINT_NAMES = [
    "head", "neck",                                         # 0, 1   -> Head-neck (2)
    "vertebral_head", "vertebral_tail",                     # 2, 3   -> Trunk (2)
    "front_left_leg", "front_left_knee", "front_left_hoof", # 4, 5, 6 -> Forelimbs (6)
    "front_right_leg", "front_right_knee", "front_right_hoof", # 7, 8, 9
    "hind_left_leg", "hind_left_knee", "hind_left_hoof",    # 10, 11, 12 -> Hindlimbs (6)
    "hind_right_leg", "hind_right_knee", "hind_right_hoof", # 13, 14, 15
    "tail_head", "tail_tail"                                # 16, 17 -> Tail (2)
]

# 5 Functional Limb Regions (Table 2 in paper)
LIMB_REGIONS = {
    "head_neck": [0, 1],
    "trunk": [2, 3],
    "forelimbs": [4, 5, 6, 7, 8, 9],
    "hindlimbs": [10, 11, 12, 13, 14, 15],
    "tail": [16, 17],
}

# Paper hyperparameters & clinical thresholds (Section II-B, II-C, II-D)
CONF_THRESHOLD = 0.60
FPS = 30
WINDOW_FRAMES = 45          # 1.5 seconds at 30 FPS
ALERT_WINDOW_FRAMES = 150   # 5.0 seconds sliding window
ALERT_RATIO_THRESHOLD = 0.40

# Lameness & Gait Anomaly Thresholds
ASYMMETRY_THRESHOLD = 0.15
STRIDE_CV_THRESHOLD = 0.25
HEALTHY_FRONT_KNEE_MEAN = 142.3
HEALTHY_FRONT_KNEE_SD = 15.6
HEALTHY_HIND_KNEE_MEAN = 138.7
HEALTHY_HIND_KNEE_SD = 18.2
HEALTHY_SPINE_MEAN = 12.4
HEALTHY_SPINE_SD = 5.3

# Composite Risk Weights: Risk = 0.5*S_gait + 0.3*S_feeding + 0.2*S_posture
RISK_WEIGHTS = {"gait": 0.5, "feeding": 0.3, "posture": 0.2}

BEHAVIOR_CLASSES = ["Standing", "Walking", "Lying", "Feeding"]
