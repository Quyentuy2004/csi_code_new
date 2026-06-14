import torch

model = torch.load(
    "modelBestValF1.pth",
    map_location="cpu"
)

model.eval()

x = torch.randn(1,1,52,351)

print("1")

# Amplitude branch
x = x.squeeze(1)

print("2", x.shape)

x = model.stem1D(x)

print("3", x.shape)

x = model.pos_encoding(x)

print("4", x.shape)

x = x.permute(0,2,1)

print("5", x.shape)

class_tokens = model.class_token_embeddings.expand(
    -1,
    x.size(0),
    -1
)

print("6", class_tokens.shape)

x = torch.cat(
    (class_tokens, x.permute(1,0,2)),
    dim=0
)

print("7", x.shape)

print("BEFORE TRANSFORMER")

y = model.transformer_encoder(x)

print("AFTER TRANSFORMER")

print(y.shape)
