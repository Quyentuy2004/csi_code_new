import re
import torch
import numpy as np

# ==========================
# LOAD MODEL
# ==========================

device = "cuda"

model = torch.load(
    "modelBestValF1.pth",
    map_location=device
)

model.eval()

# ==========================
# PARAMETER
# ==========================

WINDOW_SIZE = 351

VALID_SUBCARRIERS = (
    list(range(6, 32))
    + list(range(33, 59))
)

LABELS = {
    0: "walking",
    1: "sitting",
    2: "lying"
}

buffer = []

# ==========================
# CSI -> AMP52
# ==========================

def csi_to_amplitude(csi_raw):

    sample = np.array(csi_raw)

    amp = []

    for idx in VALID_SUBCARRIERS:

        imag = sample[idx * 2 - 1]
        real = sample[idx * 2]

        amp.append(
            np.sqrt(real**2 + imag**2)
        )

    return np.array(
        amp,
        dtype=np.float32
    )

# ==========================
# PREDICT
# ==========================

def predict_window(window):

    x = np.array(window)

    # [351,52]
    x = x.T

    # [1,52,351]
    x = np.expand_dims(x, 0)

    # [1,1,52,351]
    x = np.expand_dims(x, 0)

    x = torch.tensor(
        x,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        logits = model(x)

        pred = torch.argmax(
            logits,
            dim=1
        )

    return pred.item()

# ==========================
# SERIAL CSI
# ==========================

with open("/dev/ttyACM0", "r") as serial:

    while True:

        line = serial.readline().strip()

        if "CSI_DATA" not in line:
            continue

        match = re.search(r"\[(.*?)\]", line)

        if not match:
            continue

        try:

            csi_raw = [
                int(x)
                for x in match.group(1).split(",")
            ]

            amp52 = csi_to_amplitude(
                csi_raw
            )

            buffer.append(
                amp52
            )

            if len(buffer) > WINDOW_SIZE:
                buffer.pop(0)

            if len(buffer) < WINDOW_SIZE:
                continue

            pred = predict_window(
                buffer
            )

            print(
                LABELS[pred]
            )

        except Exception as e:

            print(e)
