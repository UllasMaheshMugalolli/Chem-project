import torch
is_available = torch.cuda.is_available()
print(f"Is CUDA (GPU) available in this environment? {is_available}")
if is_available:
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
else:
    print("\nACTION REQUIRED: Please reinstall PyTorch with CUDA support.")