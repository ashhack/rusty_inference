import unittest

import torch

from infer import resolve_device


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_uses_cuda_when_available(self) -> None:
        self.assertEqual(resolve_device("auto", cuda_available=True), torch.device("cuda"))

    def test_auto_falls_back_to_cpu_when_cuda_is_unavailable(self) -> None:
        self.assertEqual(resolve_device("auto", cuda_available=False), torch.device("cpu"))

    def test_cpu_can_be_forced_even_when_cuda_is_available(self) -> None:
        self.assertEqual(resolve_device("cpu", cuda_available=True), torch.device("cpu"))

    def test_forced_cuda_fails_clearly_when_unavailable(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot access an NVIDIA GPU"):
            resolve_device("cuda", cuda_available=False)


if __name__ == "__main__":
    unittest.main()
