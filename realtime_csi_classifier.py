"""
====================================================
Realtime CSI Action Classification
ESP32-S3 -> /dev/ttyACM0 -> ONNX Model
====================================================

Pipeline:

ESP32 CSI Packet
        ↓
Parse CSI_DATA
        ↓
Select 52 valid subcarriers
        ↓
Complex CSI
        ↓
Amplitude |CSI|
        ↓
Buffer 351 packets
        ↓
Shape (1,1,52,351)
        ↓
ONNX Runtime
        ↓
Action Prediction
====================================================
"""

# ==============================
# IMPORT LIBRARIES
# ==============================

import serial
import re
import numpy as np
import onnxruntime as ort
from collections import deque
import time


# ==============================
# CONFIGURATION
# ==============================

# Serial port của ESP32
SERIAL_PORT = "/dev/ttyACM0"

# Baudrate phải giống ESP32
BAUDRATE = 921600

# File ONNX
MODEL_PATH = "wiflexformer_opset15_sim.onnx"

# Window size đúng lúc train
WINDOW_SIZE = 351


# ==============================
# VALID SUBCARRIERS
# (giống datasets.py)
# ==============================

VALID_SUBCARRIERS = []

VALID_SUBCARRIERS += list(range(6, 32))
VALID_SUBCARRIERS += list(range(33, 59))

# Tổng cộng 52 subcarriers
CSI_SUBCARRIERS = len(VALID_SUBCARRIERS)

print("CSI_SUBCARRIERS =", CSI_SUBCARRIERS)


# ==============================
# LOAD ONNX MODEL
# ==============================

print("\nLoading ONNX model...")

session = ort.InferenceSession(MODEL_PATH)

print("Model loaded.")

print("Providers:")
print(session.get_providers())


# ==============================
# OPEN SERIAL PORT
# ==============================

print("\nOpening serial port...")

ser = serial.Serial(
    SERIAL_PORT,
    BAUDRATE,
    timeout=1
)

print("Serial connected:", SERIAL_PORT)


# ==============================
# BUFFER FOR CSI WINDOW
# ==============================

buffer = deque(maxlen=WINDOW_SIZE)

print("\nBuffer size =", WINDOW_SIZE)


# ==============================
# CLASS NAMES
# ==============================
#
# THAY THEO DATASET CỦA BẠN
#
# Ví dụ:
#
# 0 = Empty
# 1 = Human
# 2 = Multiple
#
# hoặc
#
# 0 = Sit
# 1 = Stand
# 2 = Fall
#
# ==============================

CLASS_NAMES = {
    0: "Class_0",
    1: "Class_1",
    2: "Class_2"
}


# ==============================
# CSI PARSER
# ==============================

def parse_csi_packet(line):
    """
    Input:
        CSI_DATA,...,"[0,0,0,1,2,...]"

    Output:
        amplitude vector
        shape = (52,)
    """

    # tìm vị trí dấu [
    start_idx = line.find('[')

    if start_idx == -1:
        return None

    try:

        # lấy phần mảng CSI
        csi_string = line[start_idx:]

        # convert string -> list
        raw_values = ast.literal_eval(csi_string)

        # convert -> numpy
        raw_values = np.array(
            raw_values,
            dtype=np.float32
        )

        # lưu CSI complex
        csi_complex = []

        # duyệt 52 subcarrier giống lúc train
        for sc in VALID_SUBCARRIERS:

            """
            datasets.py

            complex(
                sample[idx*2],
                sample[idx*2 -1]
            )
            """

            real = raw_values[sc * 2]

            imag = raw_values[sc * 2 - 1]

            csi_complex.append(
            )

        # convert list -> numpy
        csi_complex = np.array(csi_complex)

        # amplitude
        amplitude = np.abs(csi_complex)

        return amplitude.astype(np.float32)

    except Exception as e:

        print("\n====================")
        print(line)
        print("====================")

        print("Parse error:", e)

  	

        return None


# ==============================
# PREPARE MODEL INPUT
# ==============================

def create_model_input(buffer):
    """
    buffer:

    351 packets

    mỗi packet:
    (52,)

    =>

    (351,52)

    sau đó transpose

    =>

    (52,351)

    cuối cùng

    =>

    (1,1,52,351)
    """

    x = np.array(buffer)

    # (351,52)
    x = x.T

    # (52,351)
    x = np.expand_dims(x, axis=0)

    # (1,52,351)
    x = np.expand_dims(x, axis=0)

    # (1,1,52,351)

    return x.astype(np.float32)


# ==============================
# INFERENCE
# ==============================

def predict_action(input_tensor):

    outputs = session.run(
        None,
        {
            "input": input_tensor
        }
    )

    logits = outputs[0]

    pred = np.argmax(logits)

    confidence = np.max(logits)

    return pred, confidence


# ==============================
# MAIN LOOP
# ==============================

print("\nStart realtime CSI classification...\n")

packet_count = 0

last_inference_time = time.time()

while True:

    try:

        # đọc 1 dòng serial
        line = ser.readline()

        if len(line) == 0:
            continue

        # bytes -> string
        line = line.decode(
            "utf-8",
            errors="ignore"
        ).strip()

        # chỉ xử lý CSI_DATA
        if "CSI_DATA" not in line:
            continue

        # parse CSI
        amp = parse_csi_packet(line)

        if amp is None:
            continue

        # kiểm tra đúng 52 subcarrier
        if len(amp) != 52:
            continue

        packet_count += 1

        # thêm vào buffer
        buffer.append(amp)

        # in trạng thái mỗi 50 packet
        if packet_count % 50 == 0:

            print(
                f"Packets: {packet_count} | "
                f"Buffer: {len(buffer)}/{WINDOW_SIZE}"
            )

        # đủ dữ liệu để infer
        if len(buffer) == WINDOW_SIZE:

            # tạo input model
            model_input = create_model_input(
                buffer
            )

            # đo thời gian inference
            t0 = time.time()

            pred, conf = predict_action(
                model_input
            )

            inference_ms = (
                time.time() - t0
            ) * 1000

            class_name = CLASS_NAMES.get(
                pred,
                str(pred)
            )

            print(
                "\n================================"
            )

            print(
                "Prediction:",
                class_name
            )

            print(
                "Class ID:",
                pred
            )

            print(
                "Confidence:",
                round(float(conf), 4)
            )

            print(
                "Inference:",
                round(inference_ms, 2),
                "ms"
            )

            print(
                "================================\n"
            )

    except KeyboardInterrupt:

        print("\nStopped by user")

        break

    except Exception as e:

        print("Runtime error:", e)
