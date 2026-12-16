"""Isolate the FP32 layout operation from issue #1 without loading any model."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true",
                        help="disable the PyTorch backend for the operation in this process")
    args = parser.parse_args()
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("This check requires a ROCm device.")
    print("Python", sys.version.split()[0], "torch", torch.__version__,
          "HIP", torch.version.hip, torch.cuda.get_device_name(0))
    torch.manual_seed(0)
    layer = torch.nn.BatchNorm2d(32, dtype=torch.float32).eval()
    x = torch.randn(1, 32, 320, 320, dtype=torch.float32)
    with torch.inference_mode():
        reference = layer(x)
        gpu = torch.device("cuda:0")
        layer.to(gpu)
        x = x.to(gpu)
        if args.control:
            torch.backends.cudnn.enabled = False
        elif not torch.backends.cudnn.enabled:
            raise SystemExit("Default backend already disabled. Check the environment.")
        print("input", tuple(x.shape), x.dtype, x.device,
              "backend enabled", torch.backends.cudnn.enabled, flush=True)
        try:
            output = layer(x)
            torch.cuda.synchronize(gpu)
            if output.device != gpu:
                raise RuntimeError("Batch normalization returned a non-GPU tensor")
            torch.testing.assert_close(output.cpu(), reference, rtol=1e-5, atol=1e-6)
            print("PASS: output matches CPU within tolerance")
        finally:
            maps = Path("/proc/self/maps")
            if maps.is_file():
                for path in sorted({line.split()[-1] for line in maps.read_text().splitlines()
                                    if "libmiopen" in line.lower()}):
                    print("Loaded", path)


if __name__ == "__main__":
    main()
