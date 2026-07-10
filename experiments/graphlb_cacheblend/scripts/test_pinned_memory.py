from __future__ import annotations

import torch

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable.")

try:
    host = torch.empty(
        1024 * 1024,
        dtype=torch.float32,
        pin_memory=True,
    )
    print("Pinned allocation:", host.is_pinned())
    device = host.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    print("Pinned non-blocking H2D transfer: OK")
    print("Device tensor:", device.device)
except Exception as exc:
    raise SystemExit(f"Pinned-memory test failed: {exc}") from exc
