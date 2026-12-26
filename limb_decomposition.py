import numpy as np
from config import FPS, KEYPOINT_NAMES


class KeypointKalmanSmoother:
    """
    Lightweight 2D position-velocity Kalman smoother per keypoint across frames,
    weighting measurement noise inversely by DeepLabCut confidence/likelihood.
    """

    def __init__(self, num_kpts=None, dt=1.0 / max(FPS, 1)):
        self.num_kpts = num_kpts if num_kpts is not None else len(KEYPOINT_NAMES)
        self.dt = float(dt)

    def smooth_sequence(self, coords, confidences=None):
        arr = np.asarray(coords, dtype=float)
        if arr.ndim != 3 or arr.shape[0] == 0:
            return arr.copy()

        n_frames, n_kpts, _ = arr.shape
        out = np.zeros_like(arr, dtype=float)

        for k in range(n_kpts):
            # State: [x, y, vx, vy]
            x_state = np.array([arr[0, k, 0], arr[0, k, 1], 0.0, 0.0], dtype=float)
            p_cov = np.eye(4, dtype=float) * 25.0

            q_process = np.diag([1.5, 1.5, 12.0, 12.0])
            dt = self.dt

            f_mat = np.array(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
            h_mat = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                dtype=float,
            )

            out[0, k] = x_state[:2]

            for t in range(1, n_frames):
                # Predict
                x_pred = f_mat @ x_state
                p_pred = f_mat @ p_cov @ f_mat.T + q_process

                # Measurement & confidence-scaled measurement noise
                z = arr[t, k]
                if confidences is not None and confidences.shape[0] > t and confidences.shape[1] > k:
                    conf = float(np.clip(confidences[t, k], 0.05, 1.0))
                else:
                    conf = 0.9

                meas_var = 4.0 + 25.0 * ((1.0 - conf) ** 2)
                r_mat = np.eye(2, dtype=float) * meas_var

                # Update
                innov = z - (h_mat @ x_pred)
                s_mat = h_mat @ p_pred @ h_mat.T + r_mat
                k_gain = p_pred @ h_mat.T @ np.linalg.inv(s_mat)

                x_state = x_pred + (k_gain @ innov)
                p_cov = (np.eye(4, dtype=float) - k_gain @ h_mat) @ p_pred
                out[t, k] = x_state[:2]

        return out


def _safe_idx(num_kpts, idx, fallback=0):
    if idx < num_kpts:
        return idx
    return min(fallback, max(num_kpts - 1, 0))


def compute_gait_asymmetry(coords):
    """
    Computes a normalized left-vs-right limb excursion asymmetry index in [0, 1+].
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[0] < 2:
        return 0.0

    n_kpts = arr.shape[1]
    l_hind = _safe_idx(n_kpts, 12, 0)
    r_hind = _safe_idx(n_kpts, 15, 0)
    l_fore = _safe_idx(n_kpts, 6, 0)
    r_fore = _safe_idx(n_kpts, 9, 0)

    lh_amp = float(np.std(arr[:, l_hind, 1])) + float(np.std(arr[:, l_hind, 0])) * 0.5
    rh_amp = float(np.std(arr[:, r_hind, 1])) + float(np.std(arr[:, r_hind, 0])) * 0.5
    lf_amp = float(np.std(arr[:, l_fore, 1])) * 0.5
    rf_amp = float(np.std(arr[:, r_fore, 1])) * 0.5

    left_total = lh_amp + lf_amp + 1e-6
    right_total = rh_amp + rf_amp + 1e-6

    asym = abs(left_total - right_total) / max(left_total, right_total)
    return float(np.clip(asym, 0.0, 1.5))


def _angle_between_segments(p_a, p_vertex, p_b):
    v1 = np.asarray(p_a, dtype=float) - np.asarray(p_vertex, dtype=float)
    v2 = np.asarray(p_b, dtype=float) - np.asarray(p_vertex, dtype=float)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 140.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_knee_angles(coords):
    """
    Returns (mean_forelimb_knee_deg, mean_hindlimb_knee_deg) across frames.
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[0] == 0:
        return 142.0, 138.0

    n_kpts = arr.shape[1]
    fore_angles = []
    hind_angles = []

    for f in range(arr.shape[0]):
        fl_hip = arr[f, _safe_idx(n_kpts, 4, 0)]
        fl_knee = arr[f, _safe_idx(n_kpts, 5, 0)]
        fl_hoof = arr[f, _safe_idx(n_kpts, 6, 0)]
        fore_angles.append(_angle_between_segments(fl_hip, fl_knee, fl_hoof))

        hl_hip = arr[f, _safe_idx(n_kpts, 10, 0)]
        hl_knee = arr[f, _safe_idx(n_kpts, 11, 0)]
        hl_hoof = arr[f, _safe_idx(n_kpts, 12, 0)]
        hind_angles.append(_angle_between_segments(hl_hip, hl_knee, hl_hoof))

    return float(np.mean(fore_angles)), float(np.mean(hind_angles))


def compute_spine_curvature(coords):
    """
    Estimates dorsal spine arch/curvature in degrees using neck, mid-back, and tail_head.
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[0] == 0:
        return 12.0

    n_kpts = arr.shape[1]
    neck_idx = _safe_idx(n_kpts, 1, 0)
    mid_idx = _safe_idx(n_kpts, 2, 0)
    tail_idx = _safe_idx(n_kpts, 16 if n_kpts > 16 else 3, 0)

    angles = []
    for f in range(arr.shape[0]):
        interior_deg = _angle_between_segments(arr[f, neck_idx], arr[f, mid_idx], arr[f, tail_idx])
        deviation_deg = abs(180.0 - interior_deg)
        angles.append(deviation_deg)

    return float(np.mean(angles))


def compute_stride_frequency(coords, fps=FPS):
    """
    Estimates dominant hoof oscillation frequency (Hz) via zero-crossing / peak cadence.
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[0] < 6:
        return 0.0

    n_kpts = arr.shape[1]
    hoof_idx = _safe_idx(n_kpts, 12, 0)
    signal = arr[:, hoof_idx, 1] - np.mean(arr[:, hoof_idx, 1])

    # Count upward zero-crossings
    crossings = np.where((signal[:-1] < 0.0) & (signal[1:] >= 0.0))[0]
    duration_sec = len(signal) / float(max(fps, 1))
    if duration_sec <= 0.0 or len(crossings) == 0:
        return 0.0

    freq = len(crossings) / duration_sec
    return float(np.clip(freq, 0.0, 4.0))


def build_40d_features(coords_window, confs_window=None):
    """
    Builds a 40-dimensional spatiotemporal feature vector from a window of keypoints:
    - 25-D geometric/spatial descriptors
    - 15-D temporal/kinematic descriptors
    """
    arr = np.asarray(coords_window, dtype=float)
    if arr.ndim != 3 or arr.shape[0] == 0:
        return np.zeros(40, dtype=float)

    n_kpts = arr.shape[1]
    # 25 spatial/geometric features
    spatial_means = np.mean(arr, axis=0).flatten()  # up to 2*n_kpts
    spatial_stds = np.std(arr, axis=0).flatten()
    geom_raw = np.concatenate([spatial_means, spatial_stds])
    geom_25d = np.resize(geom_raw, 25)

    # 15 temporal/velocity/acceleration features
    if arr.shape[0] >= 2:
        vel = np.diff(arr, axis=0)
        vel_mag = np.linalg.norm(vel, axis=2)
        vel_means = np.mean(vel_mag, axis=0)
        vel_stds = np.std(vel_mag, axis=0)
    else:
        vel_means = np.zeros(n_kpts, dtype=float)
        vel_stds = np.zeros(n_kpts, dtype=float)

    asym = np.array([compute_gait_asymmetry(arr)], dtype=float)
    fore_k, hind_k = compute_knee_angles(arr)
    spine_c = compute_spine_curvature(arr)
    stride_f = compute_stride_frequency(arr)
    kin_stats = np.array([asym[0], fore_k / 180.0, hind_k / 180.0, spine_c / 90.0, stride_f], dtype=float)

    temp_raw = np.concatenate([vel_means, vel_stds, kin_stats])
    temp_15d = np.resize(temp_raw, 15)

    vec_40d = np.concatenate([geom_25d, temp_15d]).astype(float)
    return np.nan_to_num(vec_40d, nan=0.0, posinf=0.0, neginf=0.0)