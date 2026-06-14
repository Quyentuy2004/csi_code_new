import torch
from models.wiflexformer import WiFlexFormer

print("Loading model...")

model = torch.load(
    "modelBestValF1.pth",
    map_location="cpu"
)

print(type(model))
print("SUCCESS")
