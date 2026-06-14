import re
import torch
import numpy as np

# ==================================================
# LOAD MODEL
# ==================================================

print("Loading model...")

device = torch.device("cpu")

model = torch.load(
    "modelBestValF1.pth",
    map_location=device
)

model.to(device)
model.eval()

print("Model loaded.")

# ==================================================
# PARAMETER
# ==================================================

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

# ==================================================
# CSI -> AMP52
# ==================================================

def csi_to_amplitude(csi_raw):

    sample = np.array(csi_raw)

    amp = []

    for idx in VALID_SUBCARRIERS:

        imag_idx = idx * 2 - 1
        real_idx = idx * 2

        if imag_idx >= len(sample):
            return None

        if real_idx >= len(sample):
            return None

        imag = sample[imag_idx]
        real = sample[real_idx]

        amp.append(
            np.sqrt(
                real**2 + imag**2
            )
        )

    return np.array(
        amp,
        dtype=np.float32
    )

# ==================================================
# PREDICT
# ==================================================

def predict_window(window):

    x = np.array(window)

    print(
        "[DEBUG] Window shape:",
        x.shape
    )

    # [351,52]
    x = x.T

    # [52,351]

    x = np.expand_dims(
        x,
        axis=0
    )

    # [1,52,351]

    x = np.expand_dims(
        x,
        axis=0
    )

    # [1,1,52,351]

    x = torch.tensor(
        x,
        dtype=torch.float32
    ).to(device)

    print(
        "[DEBUG] Tensor shape:",
        x.shape
    )

    with torch.no_grad():

        logits = model(x)

        probs = torch.softmax(
            logits,
            dim=1
        )

        pred = torch.argmax(
            probs,
            dim=1
        )

        confidence = probs.max().item()

    return (
        pred.item(),
        confidence
    )

# ==================================================
# READ CSI
# ==================================================

print("Waiting CSI...")

with open("/dev/ttyACM0", "r") as serial:

    while True:

        try:

            line = serial.readline().strip()

            if not line:
                continue

            if not line.startswith(
                "CSI_DATA"
            ):
                continue

            match = re.search(
                r"\[(.*?)\]",
                line
            )

            if not match:
                continue

            csi_raw = [
                int(x)
                for x in match.group(1).split(",")
            ]

            print(
                "[DEBUG] CSI length:",
                len(csi_raw)
            )

            amp52 = csi_to_amplitude(
                csi_raw
            )

            if amp52 is None:
                continue

            if len(amp52) != 52:
                continue

            buffer.append(
                amp52
            )

            if len(buffer) > WINDOW_SIZE:
                buffer.pop(0)

            print(
                "[DEBUG] Buffer:",
                len(buffer),
                "/",
                WINDOW_SIZE
            )

            if len(buffer) < WINDOW_SIZE:
                continue

            pred, conf = predict_window(
                buffer
            )

            print(
                "\n================================="
            )

            print(
                "Prediction:",
                LABELS.get(
                    pred,
                    "unknown"
                )
            )

            print(
                "Confidence:",
                round(conf * 100, 2),
                "%"
            )

            print(
                "=================================\n"
            )

        except ValueError:
            continue

        except IndexError:
            continue

        except KeyboardInterrupt:

            print(
                "\nStopped."
            )

            break

        except Exception as e:

            print(
                "[ERROR]",
                e
            )
