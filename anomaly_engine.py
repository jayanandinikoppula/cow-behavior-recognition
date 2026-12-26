import numpy as np
from config import ASYMMETRY_THRESHOLD, BEHAVIOR_CLASSES


class BovineAnomalyEngine:
    """
    Combines 40-D limb/gait features with clinical thresholds to classify
    dairy cow behavior and compute a composite health-risk score.
    """

    def __init__(self):
        self.classes = list(BEHAVIOR_CLASSES) if BEHAVIOR_CLASSES else [
            "Walking",
            "Standing",
            "Lying",
            "Feeding",
        ]

    def predict_behavior(self, features_40d):
        """
        Returns (predicted_label, probability_dict) from the 40-D feature vector.
        """
        feats = np.asarray(features_40d, dtype=float).flatten()
        mean_val = float(np.mean(np.abs(feats))) if feats.size > 0 else 0.0

        # Heuristic probability distribution derived from motion magnitude
        motion_score = float(np.clip(mean_val / 25.0, 0.0, 1.0))
        walk_prob = float(np.clip(0.25 + 0.55 * motion_score, 0.05, 0.85))
        stand_prob = float(np.clip(0.35 - 0.15 * motion_score, 0.05, 0.65))
        feed_prob = float(np.clip(0.22 - 0.10 * motion_score, 0.05, 0.50))
        lie_prob = float(np.clip(0.18 - 0.10 * motion_score, 0.05, 0.45))

        raw_probs = np.array([walk_prob, stand_prob, lie_prob, feed_prob], dtype=float)
        raw_probs = raw_probs / np.sum(raw_probs)

        labels = ["Walking", "Standing", "Lying", "Feeding"]
        prob_dict = {lbl: float(p) for lbl, p in zip(labels, raw_probs)}
        best_label = labels[int(np.argmax(raw_probs))]
        return best_label, prob_dict

    def evaluate_clinical_risk(
        self,
        behavior_label,
        asymmetry_index,
        fore_knee_deg,
        hind_knee_deg,
        spine_deg,
        stride_hz,
        feeding_sec,
    ):
        """
        Computes a composite health-risk score in [0.0, 1.0], a short status label,
        and a list of clinical alert messages.
        """
        risk = 0.0
        alerts = []

        if asymmetry_index > ASYMMETRY_THRESHOLD:
            excess = min((asymmetry_index - ASYMMETRY_THRESHOLD) / 0.60, 0.45)
            risk += 0.25 + excess
            alerts.append(
                f"Elevated Gait Asymmetry ({asymmetry_index:.3f} > {ASYMMETRY_THRESHOLD:.3f}) — possible locomotion score >= 2."
            )

        if fore_knee_deg < 128.0 or hind_knee_deg < 125.0:
            risk += 0.15
            alerts.append(
                f"Joint flexion / stiffness detected (Forelimb: {fore_knee_deg:.1f}°, Hindlimb: {hind_knee_deg:.1f}°)."
            )

        if spine_deg > 18.0:
            risk += 0.15
            alerts.append(
                f"Arched / hunched spine curvature ({spine_deg:.1f}° > 18.0°) — indicator of discomfort or lameness."
            )

        if stride_hz > 0.0 and (stride_hz < 0.75 or stride_hz > 1.85):
            risk += 0.10
            alerts.append(
                f"Stride frequency outside normal range ({stride_hz:.2f} Hz vs 1.0–1.5 Hz)."
            )

        if behavior_label == "Feeding" and feeding_sec < 10.0:
            risk += 0.15
            alerts.append(
                f"Short head-lowered feeding duration ({feeding_sec:.1f}s) — monitor feed intake."
            )

        risk = float(np.clip(risk, 0.0, 1.0))

        if risk >= 0.65:
            status = "High Risk — Veterinary Check Recommended"
        elif risk >= 0.30:
            status = "Moderate Risk — Early Gait/Behavior Deviation"
        else:
            status = "Normal — Healthy Locomotion & Behavior"

        return risk, status, alerts