from pathlib import Path
import unittest

from space_lidar_relative_navigation.desktop import build_cli_command


class DesktopCommandTests(unittest.TestCase):
    def test_build_mapping_command(self):
        command = build_cli_command(Path("session.yaml"), "map")

        self.assertEqual(command[-3:], ["map", "--config", "session.yaml"])

    def test_build_localization_command_requires_map(self):
        with self.assertRaisesRegex(ValueError, "map path"):
            build_cli_command(Path("session.yaml"), "localize")

    def test_build_localization_command(self):
        command = build_cli_command(Path("session.yaml"), "localize", "target_map.pcd")

        self.assertEqual(command[-5:], ["localize", "--config", "session.yaml", "--map", "target_map.pcd"])


if __name__ == "__main__":
    unittest.main()
