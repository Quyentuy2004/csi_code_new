import torch

model = torch.load(
    "modelBestValF1.pth",
    map_location="cpu"
)

model.eval()

x = torch.randn(
    1,
    1,
    52,
    351
)

with torch.no_grad():

    out = model(x)

    prob = torch.softmax(
        out,
        dim=1
    )

print("Output shape:", out.shape)
print("Probabilities:", prob)
print("Prediction:", torch.argmax(prob, dim=1).item())
