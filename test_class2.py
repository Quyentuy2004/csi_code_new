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
STRIDE = 10  # Chạy inference mỗi 10 packets để giảm tải cho Jetson

# ==================================================
# VALID SUBCARRIERS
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
print("Providers:", session.get_providers())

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
# BUFFER & STATS GLOBALS
# ==================================================

buffer = deque(maxlen=WINDOW_SIZE)

# Metrics tracking
packet_count = 0
last_csi_id = -1
lost_packets = 0
total_tracked = 0
start_time = time.time()
stride_counter = 0
prev_mean = 0.0

# ==================================================
# CSI PARSER
# ==================================================

def parse_csi_packet(line):
    try:
        start = line.find('[')
        end = line.rfind(']')

        if start == -1 or end == -1:
            return -1, None

        # Trích xuất CSI ID an toàn bằng Regex (lấy số đầu tiên ngay sau chuỗi CSI_DATA)
        prefix = line[:start]
        id_match = re.search(r'CSI_DATA\D*?(\d+)', prefix)
        csi_id = int(id_match.group(1)) if id_match else -1

        # Lấy phần dữ liệu giữa [], dọn dẹp lỗi comma của ESP32
        csi_str = line[start + 1:end]
        csi_str = re.sub(r',+', ',', csi_str)

        # Parsing nhanh bằng numpy thay vì ast.literal_eval
        raw_values = np.fromstring(csi_str, sep=',', dtype=np.float32)

        if len(raw_values) < 118:
            return csi_id, None

        csi_complex = []
        for sc in VALID_SUBCARRIERS:
            real = raw_values[sc * 2]
            imag = raw_values[sc * 2 - 1]
            csi_complex.append(complex(real, imag))

        csi_complex = np.array(csi_complex)
        amplitude = np.abs(csi_complex).astype(np.float32)

        return csi_id, amplitude

    except Exception as e:
        # Tắt in error spam liên tục, có thể bật lại nếu cần debug sâu
        # print("Parse error:", e)
        return -1, None

# ==================================================
# PREPARE INPUT
# ==================================================

def create_model_input(buf):
    x = np.array(buf)
    # (351,52)
    x = x.T
    # (52,351)
    x = np.expand_dims(x, axis=0)
    # (1,52,351)
    x = np.expand_dims(x, axis=0)
    # Return shape: (1,1,52,351)
    return x.astype(np.float32)

# ==================================================
# INFERENCE
# ==================================================

def predict_action(input_tensor):
    outputs = session.run(None, {"input": input_tensor})
    
    # Lấy Logits từ output
    logits = outputs[0][0]  # Shape (3,)
    
    # Tính Softmax an toàn
    exp_logits = np.exp(logits - np.max(logits))
    softmax = exp_logits / np.sum(exp_logits)
    
    pred = int(np.argmax(logits))
    
    return pred, logits, softmax

# ==================================================
# MAIN
# ==================================================

print("\nStart realtime CSI classification...\n")

while True:
    try:
        line = ser.readline()
        if len(line) == 0:
            continue

        line = line.decode("utf-8", errors="ignore").strip()

        if "CSI_DATA" not in line:
            continue

        csi_id, amp = parse_csi_packet(line)
        if amp is None or len(amp) != 52:
            continue

        # Đếm Packet & Loss Rate theo CSI ID
        packet_count += 1
        if csi_id != -1:
            if last_csi_id != -1:
                diff = csi_id - last_csi_id
                if diff > 1:
                    lost_packets += (diff - 1)
            last_csi_id = csi_id
            total_tracked += 1

        buffer.append(amp)

        if len(buffer) < WINDOW_SIZE:
            continue

        # Giảm tải Inference qua Stride
        stride_counter += 1
        if stride_counter % STRIDE != 0:
            continue

        # ----------------------------------------------
        # BẮT ĐẦU TÍNH TOÁN & INFERENCE
        # ----------------------------------------------
        t0 = time.time()
        model_input = create_model_input(buffer)
        pred, logits, softmax = predict_action(model_input)
        inference_time = (time.time() - t0) * 1000

        # Tính Stats (Mean, Std, Min, Max, Delta Mean)
        np_buf = np.array(buffer)
        c_mean = float(np.mean(np_buf))
        c_std = float(np.std(np_buf))
        c_min = float(np.min(np_buf))
        c_max = float(np.max(np_buf))
        
        delta_mean = abs(c_mean - prev_mean) if prev_mean != 0.0 else 0.0
        prev_mean = c_mean

        # Tính CSI Rate & Loss Rate
        elapsed = time.time() - start_time
        csi_rate = (packet_count / elapsed) if elapsed > 0 else 0.0
        
        total_expected = total_tracked + lost_packets
        loss_rate = (lost_packets / total_expected * 100) if total_expected > 0 else 0.0

        label = CLASS_NAMES.get(pred, str(pred))
        logits_str = " ".join([f"{val:.2f}" for val in logits])

        # ----------------------------------------------
        # IN RA CONSOLE NHƯ YÊU CẦU
        # ----------------------------------------------
        print("\n===================================")
        print(f"CSI ID        : {csi_id}")
        print(f"Packets       : {packet_count}")
        print(f"Buffer        : {len(buffer)}")
        print(f"Stride        : {STRIDE}")
        print()
        print(f"Lost Packets  : {lost_packets}")
        print(f"Loss Rate     : {loss_rate:.2f}%")
        print()
        print(f"CSI Rate      : {csi_rate:.1f} pkt/s")
        print()
        print(f"Mean          : {c_mean:.3f}")
        print(f"Delta Mean    : {delta_mean:.5f}")
        print(f"Std           : {c_std:.3f}")
        print(f"Min           : {c_min:.3f}")
        print(f"Max           : {c_max:.3f}")
        print()
        print(f"Prediction    : {label}")
        print(f"Class ID      : {pred}")
        print()
        print(f"LOGITS        : [{logits_str}]")
        print()
        for i, prob in enumerate(softmax):
            print(f"Class {i}: {prob * 100:.2f}%")
        print()
        print(f"Inference     : {inference_time:.2f} ms")
        print("===================================")

    except KeyboardInterrupt:
        print("\nStopped")
        break
    except Exception as e:
        print("Runtime error:", e)
