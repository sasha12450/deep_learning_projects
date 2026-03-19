import torch
print(f"✅ PyTorch {torch.__version__}")
print(f"✅ CUDA доступен: {torch.cuda.is_available()}")
x = torch.tensor([1, 2, 3])
print(f"✅ Тест: {x}")
