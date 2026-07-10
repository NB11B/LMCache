from __future__ import annotations

import torch

from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("is_uva_available:", is_uva_available())

cpu = torch.zeros(16, dtype=torch.int64, device="cpu", pin_memory=True)
print("CPU pinned:", cpu.is_pinned())
view = get_accelerator_view_from_cpu_tensor(cpu)
print("UVA view:", view.device, view.shape, view.dtype)
