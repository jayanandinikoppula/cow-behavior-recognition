# Dairy Cow Abnormal Behavior Recognition (`cow_behavior_web`)

Python web application that uses **DeepLabCut-based computer vision**, **limb decomposition**, and **anomaly detection** to recognize abnormal behavior in dairy cows.

## Project Structure
- `app.py` — Main web application entry point
- `dlc_bridge.py` — DeepLabCut keypoint integration
- `limb_decomposition.py` — Pose and limb feature extraction
- `anomaly_engine.py` — Abnormal behavior detection and scoring
- `config.py` — Application configuration
- `make_sample_csv.py` — Utility to generate sample keypoint data
- `sample_dlc_keypoints.csv` — Sample DeepLabCut keypoint dataset
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
python app.py
