import torch

print("1")

model = torch.load(
    "modelBestValF1.pth",
    map_location="cpu"
)

print("2")

model.eval()

print("3")

x = torch.randn(1,1,52,351)

print("4")

with torch.no_grad():
    out = model(x)

print("5")

print(out.shape)

