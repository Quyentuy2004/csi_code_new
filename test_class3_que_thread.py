#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import numpy as np
import onnxruntime as ort
from collections import deque
import time
import re
import threading
import queue
import sys

# ==================================================
# CONFIG
# ==================================================

SERIAL_PORT = "/dev/ttyACM0"
BAUDRATE = 921600

MODEL_PATH = "wiflexformer_opset15_sim.onnx"

WINDOW_SIZE = 351
STRIDE = 10  # Chạy inference mỗi 10 packets

# ==================================================
# VALID SUBCARRIERS & LABELS
# ==================================================

VALID_SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))
CSI_SUBCARRIERS = len(VALID_SUBCARRIERS)

CLASS_NAMES = {
    0: "Class_0",
    1: "Class_1",
    2: "Class_2"
}

# ==================================================
# GLOBALS cho Multithreading
# ==================================================

# Queue lưu trữ raw data từ Serial. Maxsize=5000 để chống tràn RAM nếu AI chạy quá chậm.
data_queue = queue.Queue(maxsize=5000)

# Cờ báo hiệu dừng chương trình
stop_event = threading.Event()

# ==================================================
# LOAD MODEL
# ==================================================

print("\nLoading ONNX model ...")
session = ort.InferenceSession(MODEL_PATH)
print("Model loaded")
print("Providers:", session.get_providers())

# ==================================================
# INFERENCE FUNCTIONS
# ==================================================

def create_model_input(buf):
    x = np.array(buf).T
    x = np.expand_dims(x, axis=0)
    x = np.expand_dims(x, axis=0)
    return x.astype(np.float32)

def predict_action(input_tensor):
    outputs = session.run(None, {"input": input_tensor})
    logits = outputs[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    softmax = exp_logits / np.sum(exp_logits)
    pred = int(np.argmax(logits))
    return pred, logits, softmax

# ==================================================
# THREAD 1: SERIAL READER (PRODUCER)
# Tốc độ cực nhanh, chỉ đọc và đẩy vào Queue
# ==================================================

def serial_reader_thread():
    print("\nOpening serial...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
        print("Connected:", SERIAL_PORT)
    except Exception as e:
        print("Không thể mở Serial:", e)
        stop_event.set()
        return

    while not stop_event.is_set():
        try:
            line = ser.readline()
            if len(line) == 0:
                continue

            line_str = line.decode("utf-8", errors="ignore").strip()
            
            if "CSI_DATA" not in line_str:
                continue

            # Bóc tách CSI ID siêu tốc
            start = line_str.find('[')
            if start == -1:
                continue
            
            prefix = line_str[:start]
            id_match = re.search(r'CSI_DATA\D*?(\d+)', prefix)
            csi_id = int(id_match.group(1)) if id_match else -1

            # Đẩy vào Queue để Thread 2 xử lý. 
            # Dùng put_nowait để không bao giờ block luồng đọc Serial.
            try:
                data_queue.put_nowait((csi_id, line_str, start))
            except queue.Full:
                pass # Queue đầy (Jetson xử lý không kịp 5000 packets)

        except Exception as e:
            if not stop_event.is_set():
                print("Lỗi đọc Serial:", e)

    ser.close()
    print("Serial closed.")

# ==================================================
# THREAD 2: DATA PROCESSOR & AI (CONSUMER)
# Lấy từ Queue, Parse sang Numpy và chạy AI
# ==================================================

def processor_thread():
    buffer = deque(maxlen=WINDOW_SIZE)
    
    packet_count = 0
    last_csi_id = -1
    lost_packets = 0
    total_tracked = 0
    stride_counter = 0
    prev_mean = 0.0
    start_time = time.time()

    print("\nStart realtime CSI classification...\n")

    while not stop_event.is_set():
        try:
            # Chờ lấy data từ queue (timeout 0.1s để check stop_event)
            csi_id, line_str, start_idx = data_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            # 1. PARSE DỮ LIỆU
            end_idx = line_str.rfind(']')
            if end_idx == -1:
                continue
                
            csi_str = line_str[start_idx + 1:end_idx]
            csi_str = re.sub(r',+', ',', csi_str)
            raw_values = np.fromstring(csi_str, sep=',', dtype=np.float32)

            if len(raw_values) < 118:
                continue

            csi_complex = [complex(raw_values[sc * 2], raw_values[sc * 2 - 1]) for sc in VALID_SUBCARRIERS]
            amp = np.abs(csi_complex).astype(np.float32)

            if len(amp) != 52:
                continue

            # 2. TRACKING PACKET LOSS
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

            # 3. CHẠY AI INFERENCE THEO STRIDE
            stride_counter += 1
            if stride_counter % STRIDE != 0:
                continue

            t0 = time.time()
            model_input = create_model_input(buffer)
            pred, logits, softmax = predict_action(model_input)
            inference_time = (time.time() - t0) * 1000

            # 4. TÍNH TOÁN THỐNG KÊ
            np_buf = np.array(buffer)
            c_mean = float(np.mean(np_buf))
            c_std = float(np.std(np_buf))
            c_min = float(np.min(np_buf))
            c_max = float(np.max(np_buf))
            
            delta_mean = abs(c_mean - prev_mean) if prev_mean != 0.0 else 0.0
            prev_mean = c_mean

            elapsed = time.time() - start_time
            csi_rate = (packet_count / elapsed) if elapsed > 0 else 0.0
            
            total_expected = total_tracked + lost_packets
            loss_rate = (lost_packets / total_expected * 100) if total_expected > 0 else 0.0

            label = CLASS_NAMES.get(pred, str(pred))
            logits_str = " ".join([f"{val:.2f}" for val in logits])

            # 5. IN RA MÀN HÌNH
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
            print(f"Q-Size        : {data_queue.qsize()}") # In thêm size của hàng đợi để debug
            print("===================================")

        except Exception as e:
            print("Lỗi xử lý:", e)

# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":
    # Khởi tạo 2 luồng
    reader = threading.Thread(target=serial_reader_thread, daemon=True)
    processor = threading.Thread(target=processor_thread, daemon=True)

    # Chạy luồng
    reader.start()
    processor.start()

    try:
        # Vòng lặp main chỉ để giữ chương trình sống và bắt tín hiệu Ctrl+C
        while True:
            time.sleep(0.5)
            if not reader.is_alive() or not processor.is_alive():
                break
    except KeyboardInterrupt:
        print("\nNhận tín hiệu dừng (Ctrl+C)...")
    finally:
        # Gửi tín hiệu dừng cho các luồng
        stop_event.set()
        
        # Chờ các luồng đóng an toàn
        print("Đang dọn dẹp các luồng...")
        reader.join(timeout=2.0)
        processor.join(timeout=2.0)
        print("Đã dừng hoàn toàn.")
        sys.exit(0)
