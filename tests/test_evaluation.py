import unittest

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from space_lidar_relative_navigation.slam.evaluation import evaluate_pose_dataframes
from space_lidar_relative_navigation.transforms import make_transform, matrix_to_row


class EvaluationTests(unittest.TestCase):
    def test_fixed_map_frame_alignment_removes_gauge_transform(self):
        fixed_alignment = make_transform(
            Rotation.from_euler("z", 18.0, degrees=True).as_matrix(),
            np.array([3.0, -1.0, 0.4]),
        )
        estimated_poses = [
            make_transform(np.eye(3), np.array([0.0, 0.0, 0.0])),
            make_transform(Rotation.from_euler("y", 3.0, degrees=True).as_matrix(), np.array([0.3, 0.0, 0.0])),
        ]

        estimated_rows = []
        truth_rows = []
        for frame_id, estimated in enumerate(estimated_poses):
            truth = estimated @ fixed_alignment
            estimated_row = {"frame_id": frame_id}
            estimated_row.update(matrix_to_row(estimated, "T_L_T"))
            truth_row = {"frame_id": frame_id}
            truth_row.update(matrix_to_row(truth, "T_L_T"))
            estimated_rows.append(estimated_row)
            truth_rows.append(truth_row)

        metrics = evaluate_pose_dataframes(
            pd.DataFrame(estimated_rows),
            pd.DataFrame(truth_rows),
            align_estimated_map_frame=True,
        )

        self.assertLess(metrics["translation_rmse_m"], 1e-10)
        self.assertLess(metrics["rotation_rmse_deg"], 1e-10)


if __name__ == "__main__":
    unittest.main()
