#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import numpy as np
import onnxruntime as ort
from collections import deque
import time
import re

# ==================================================
# CONFIG
# ==================================================

SERIAL_PORT = "/dev/ttyACM0"
BAUDRATE = 921600

MODEL_PATH = "wiflexformer_opset15_sim.onnx"

WINDOW_SIZE = 351

# ==================================================
# VALID SUBCARRIERS
# datasets.py
# ==================================================

VALID_SUBCARRIERS = list(range(6, 32))
VALID_SUBCARRIERS += list(range(33, 59))

CSI_SUBCARRIERS = len(VALID_SUBCARRIERS)

print("CSI_SUBCARRIERS =", CSI_SUBCARRIERS)

# ==================================================
# LABELS
# ==================================================

CLASS_NAMES = {
    0: "Class_0",
    1: "Class_1",
    2: "Class_2"
}

# ==================================================
# LOAD MODEL
# ==================================================

print("\nLoading ONNX model ...")

session = ort.InferenceSession(MODEL_PATH)

print("Model loaded")

print("Providers:")
print(session.get_providers())

# ==================================================
# SERIAL
# ==================================================

print("\nOpening serial...")

ser = serial.Serial(
    SERIAL_PORT,
    BAUDRATE,
    timeout=1
)

print("Connected:", SERIAL_PORT)

# ==================================================
# BUFFER
# ==================================================

buffer = deque(maxlen=WINDOW_SIZE)

# ==================================================
# CSI PARSER
# ==================================================

def parse_csi_packet(line):

    try:

        start = line.find('[')
        end = line.rfind(']')

        if start == -1 or end == -1:
            return None

        # lấy phần giữa []
        csi_str = line[start + 1:end]

        # sửa lỗi ,, nếu ESP32 log lỗi
        csi_str = re.sub(r',+', ',', csi_str)

        raw_values = np.fromstring(
            csi_str,
            sep=',',
            dtype=np.float32
        )

        if len(raw_values) == 0:
            return None

        # debug lần đầu
        global printed_raw_len

        if not printed_raw_len:

            print("\n===================================")
            print("RAW CSI LENGTH =", len(raw_values))
            print("FIRST 20 VALUES:")
            print(raw_values[:20])
            print("===================================\n")

            printed_raw_len = True

        # cần tối thiểu tới index 116
        if len(raw_values) < 118:
            return None

        csi_complex = []

        for sc in VALID_SUBCARRIERS:

            real = raw_values[sc * 2]
            imag = raw_values[sc * 2 - 1]

            csi_complex.append(
                complex(real, imag)
            )

        csi_complex = np.array(csi_complex)

        amplitude = np.abs(csi_complex)

        return amplitude.astype(np.float32)

    except Exception as e:

        print("Parse error:", e)

        return None

# ==================================================
# PREPARE INPUT
# ==================================================

def create_model_input(buffer):

    x = np.array(buffer)

    # (351,52)
    x = x.T

    # (52,351)
    x = np.expand_dims(x, axis=0)

    # (1,52,351)
    x = np.expand_dims(x, axis=0)

    # (1,1,52,351)

    return x.astype(np.float32)

# ==================================================
# INFERENCE
# ==================================================

def predict_action(input_tensor):

    outputs = session.run(
        None,
        {
            "input": input_tensor
        }
    )

    logits = outputs[0]

    pred = int(np.argmax(logits))

    conf = float(np.max(logits))

    return pred, conf

# ==================================================
# MAIN
# ==================================================

printed_raw_len = False
printed_amp = False

packet_count = 0

print("\nStart realtime CSI classification...\n")

while True:

    try:

        line = ser.readline()

        if len(line) == 0:
            continue

        line = line.decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if "CSI_DATA" not in line:
            continue

        amp = parse_csi_packet(line)

        if amp is None:
            continue

        if len(amp) != 52:
            continue

        if not printed_amp:

            print("Amplitude shape =", amp.shape)

            print("First 10 amplitudes:")

            print(amp[:10])

            printed_amp = True

        buffer.append(amp)

        packet_count += 1

        if packet_count % 50 == 0:

            print(
                f"Packets={packet_count} "
                f"Buffer={len(buffer)}/{WINDOW_SIZE}"
            )

        if len(buffer) < WINDOW_SIZE:
            continue

        model_input = create_model_input(buffer)

        t0 = time.time()

        pred, conf = predict_action(
            model_input
        )

        inference_time = (
            time.time() - t0
        ) * 1000

        label = CLASS_NAMES.get(
            pred,
            str(pred)
        )

        print("\n===================================")

        print("Prediction :", label)

        print("Class ID   :", pred)

        print("Confidence :", round(conf, 4))

        print(
            "Inference  :",
            round(inference_time, 2),
            "ms"
        )

        print("===================================\n")

    except KeyboardInterrupt:

        print("\nStopped")

        break

    except Exception as e:

        print("Runtime error:", e)
