"""Check CUDA library discovery across an ASR venv and inherited F3-VA packages."""

import tempfile
import shlex
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from f3va_asr_runtime import library_directories


class CUDALibraryPathTests(unittest.TestCase):
    def test_installer_accepts_k2_without_dunder_version(self):
        # Execute both real installer snippets with an importable module exposing
        # no __version__, matching the server wheel. No CUDA/package downloads.
        source = (Path(__file__).resolve().parents[2] / "research/scripts/setup_f3va_asr.sh").read_text(encoding="utf-8")
        codes = []
        for line in source.splitlines():
            if " -c " in line and ("import k2" in line or "import torch, k2" in line):
                tokens = shlex.split(line)
                codes.append(tokens[tokens.index("-c") + 1])
        self.assertEqual(len(codes), 2)
        fake_k2 = types.SimpleNamespace(RaggedTensor=lambda value: types.SimpleNamespace(to=lambda device: value))
        fake_torch = types.SimpleNamespace(__version__="2.5.1+cu118", cuda=types.SimpleNamespace(
            is_available=lambda: True, get_device_name=lambda _: "mock 4090"))
        modules = {"k2": fake_k2, "torch": fake_torch, "lhotse": types.SimpleNamespace(__version__="test")}
        with patch.dict("sys.modules", modules), patch("builtins.print"), patch(
                "importlib.metadata.version", return_value="1.24.4.dev20250715+cuda11.8.torch2.5.1"):
            for code in codes:
                exec(code, {})
        with patch.dict("sys.modules", modules), patch("importlib.metadata.version", return_value="1.24.4+cpu"):
            with self.assertRaises(AssertionError):
                exec(codes[0], {})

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
