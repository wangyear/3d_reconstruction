import os
from pathlib import Path
import sys
import unittest

from space_lidar_relative_navigation.cli import build_parser
from space_lidar_relative_navigation.desktop import build_child_environment, build_cli_command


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

    def test_localization_output_defaults_to_yaml_configuration(self):
        args = build_parser().parse_args(["localize", "--map", "target_map.pcd"])

        self.assertIsNone(args.output)

    @unittest.skipUnless(os.name == "nt", "Conda DLL paths are Windows-specific.")
    def test_child_environment_keeps_conda_dll_path_first(self):
        environment = build_child_environment({"PATH": "base-path"})
        prefix = Path(sys.executable).resolve().parent

        self.assertTrue(environment["PATH"].startswith(str(prefix / "Library" / "bin")))
        self.assertIn("base-path", environment["PATH"])


if __name__ == "__main__":
    unittest.main()
