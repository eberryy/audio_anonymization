"""Check CUDA library discovery across an ASR venv and inherited F3-VA packages."""

import tempfile
import unittest
from pathlib import Path

from f3va_asr_runtime import library_directories


class CUDALibraryPathTests(unittest.TestCase):
    def test_venv_and_inherited_libraries_are_found_without_importing_torch(self):
        workspace = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=workspace) as temporary:
            root = Path(temporary).resolve()
            assert root.is_relative_to(workspace)
            local, inherited = root / "asr", root / "f3va"
            expected = [local / "nvidia/cuda_nvrtc/lib", inherited / "nvidia/cublas/lib",
                        inherited / "torch/lib"]
            for path in expected:
                path.mkdir(parents=True)
            found = library_directories(["", str(local), str(inherited), str(local)])
            self.assertEqual(found, list(map(str, expected)))

    def test_missing_directories_do_not_add_empty_loader_entries(self):
        self.assertEqual(library_directories(["", "/nonexistent-f3va-test-site-packages"]), [])


if __name__ == "__main__":
    unittest.main()
