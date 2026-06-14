import torch

model = torch.load(
    "modelBestValF1.pth",
    map_location="cpu"
)

model.eval()

x = torch.randn(1,52,351)

print("INPUT", x.shape)

for i, layer in enumerate(model.stem1D):

    print("\nLayer", i)
    print(type(layer))

    x = layer(x)

    print("Output:", x.shape)
