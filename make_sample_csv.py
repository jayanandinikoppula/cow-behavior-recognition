import numpy as np
import pandas as pd
from config import KEYPOINT_NAMES
from dlc_bridge import generate_demo_cow_sequence

coords, confs = generate_demo_cow_sequence("Lame Cow (LS >= 2)", num_frames=180)
scorer = "DLC_resnet101_DairyCowLimbPose_150"

tuples = []
data_cols = []
for idx, bp in enumerate(KEYPOINT_NAMES):
    tuples.extend([(scorer, bp, "x"), (scorer, bp, "y"), (scorer, bp, "likelihood")])
    data_cols.extend([coords[:, idx, 0], coords[:, idx, 1], confs[:, idx]])

columns = pd.MultiIndex.from_tuples(tuples, names=["scorer", "bodyparts", "coords"])
df_dlc = pd.DataFrame(np.column_stack(data_cols), columns=columns)
df_dlc.index.name = "frames"
df_dlc.to_csv("sample_dlc_keypoints.csv")
print("Created sample_dlc_keypoints.csv successfully!")