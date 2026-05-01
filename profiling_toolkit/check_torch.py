import torch
print("CUDA version:", torch.version.cuda)
print("Arch list:", torch.cuda.get_arch_list())
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
