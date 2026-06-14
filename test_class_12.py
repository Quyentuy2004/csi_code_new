#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import numpy as np
import onnxruntime as ort
from collections import deque
import time
import threading
import sys
import re

# ==================================================
# CONFIG
# ==================================================

SERIAL_PORT = "/dev/ttyACM0"
BAUDRATE = 921600

MODEL_PATH = "wiflexformer_opset15_sim.onnx"

WINDOW_SIZE = 351
STRIDE = 40

VALID_SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))
CSI_SUBCARRIERS = len(VALID_SUBCARRIERS)

CLASS_NAMES = {
    0: "Class_0",
    1: "Class_1",
    2: "Class_2"
}

# ==================================================
# VÙNG NHỚ DÙNG CHUNG (SHARED MEMORY)
# ==================================================

# Bộ đệm lưu đúng 351 khung hình gần nhất
shared_buffer = deque(maxlen=WINDOW_SIZE)

# Lưu trữ các thông số thống kê để truyền giữa 2 luồng
shared_stats = {
    "csi_id": -1,
    "packet_count": 0,
    "lost_packets": 0,
    "total_tracked": 0,
    "last_id": -1
}

# Khóa an toàn để tránh xung đột đọc/ghi
data_lock = threading.Lock()

# ==================================================
# THREAD 1: SIÊU THU THẬP (Chỉ đọc và đẩy vào RAM)
# ==================================================

def serial_worker():
    print("\n[Trạm Thu] Đang mở kết nối Serial...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUDRATE)
    except Exception as e:
        print("[Trạm Thu] Lỗi mở cổng:", e)
        return

    id_pattern = re.compile(r'CSI_DATA\D*?(\d+)')
    raw_bytes = b''
    
    print("[Trạm Thu] Đã kết nối. Đang lấy dữ liệu liên tục...")
    
    while True:
        try:
            # Hút dữ liệu khối lớn từ OS
            waiting = ser.in_waiting
            if waiting > 0:
                raw_bytes += ser.read(waiting)
                
                # Tự cắt thành các dòng
                if b'\n' in raw_bytes:
                    lines = raw_bytes.split(b'\n')
                    raw_bytes = lines.pop() # Giữ lại phần dư chưa có \n
                    
                    for line in lines:
                        if not line: continue
                        
                        line_str = line.decode('utf-8', 'ignore').strip()
                        idx_csi = line_str.find("CSI_DATA")
                        if idx_csi == -1: continue

                        start_idx = line_str.find('[', idx_csi)
                        end_idx = line_str.rfind(']')
                        if start_idx == -1 or end_idx == -1: continue

                        # Trích xuất dữ liệu
                        m = id_pattern.search(line_str[:start_idx])
                        csi_id = int(m.group(1)) if m else -1

                        csi_str = line_str[start_idx + 1 : end_idx]
                        csi_str = csi_str.replace(",,,", ",").replace(",,", ",")
                        
                        raw_values = np.fromstring(csi_str, sep=',', dtype=np.float32)
                        if len(raw_values) < 118: continue

                        csi_complex = [complex(raw_values[sc * 2], raw_values[sc * 2 - 1]) for sc in VALID_SUBCARRIERS]
                        amp = np.abs(csi_complex).astype(np.float32)
                        if len(amp) != 52: continue

                        # Khóa 1 micro-giây để cập nhật vùng nhớ chung
                        with data_lock:
                            shared_stats["packet_count"] += 1
                            if csi_id != -1:
                                if shared_stats["last_id"] != -1:
                                    diff = csi_id - shared_stats["last_id"]
                                    if diff > 1:
                                        shared_stats["lost_packets"] += (diff - 1)
                                shared_stats["last_id"] = csi_id
                                shared_stats["total_tracked"] += 1
                                shared_stats["csi_id"] = csi_id
                            
                            shared_buffer.append(amp)
            else:
                time.sleep(0.001) # Nhường CPU 1ms nếu không có dữ liệu
        except Exception as e:
            print("[Trạm Thu] Lỗi:", e)
            break

# ==================================================
# THREAD 2: TRẠM AI (Lấy Snapshot để dự đoán)
# ==================================================

def create_model_input(buf):
    x = np.array(buf).T
    x = np.expand_dims(x, axis=0)
    x = np.expand_dims(x, axis=0)
    return x.astype(np.float32)

def ai_worker():
    print("\n[Trạm AI] Đang nạp ONNX Model (Chạy CPU 2 luồng)...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    
    session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=['CPUExecutionProvider'])
    print("[Trạm AI] Mô hình đã sẵn sàng!\n")
    
    start_time = time.time()
    last_inference_packets = 0
    prev_mean = 0.0
    
    while True:
        time.sleep(0.005) # Kiểm tra dữ liệu liên tục
        
        with data_lock:
            current_packets = shared_stats["packet_count"]
            buf_len = len(shared_buffer)
            
        if buf_len < WINDOW_SIZE:
            continue
            
        # Kiểm tra xem đã đủ STRIDE để chạy tiếp chưa
        if current_packets - last_inference_packets >= STRIDE:
            
            # 1. Chụp nhanh (Snapshot) toàn bộ vùng nhớ
            with data_lock:
                local_buffer = list(shared_buffer)
                c_id = shared_stats["csi_id"]
                c_packets = shared_stats["packet_count"]
                c_lost = shared_stats["lost_packets"]
                c_tracked = shared_stats["total_tracked"]
                
            last_inference_packets = c_packets
            
            # 2. Bắt đầu Inference (ONNX sẽ nhả khóa GIL tại đây)
            t0 = time.time()
            model_input = create_model_input(local_buffer)
            outputs = session.run(None, {"input": model_input})
            logits = outputs[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            softmax = exp_logits / np.sum(exp_logits)
            pred = int(np.argmax(logits))
            inference_time = (time.time() - t0) * 1000
            
            # 3. Tính toán thống kê
            np_buf = np.array(local_buffer)
            c_mean = float(np.mean(np_buf))
            c_std = float(np.std(np_buf))
            c_min = float(np.min(np_buf))
            c_max = float(np.max(np_buf))
            
            delta_mean = abs(c_mean - prev_mean) if prev_mean != 0.0 else 0.0
            prev_mean = c_mean
            
            elapsed = time.time() - start_time
            csi_rate = (c_packets / elapsed) if elapsed > 0 else 0.0
            
            total_expected = c_tracked + c_lost
            loss_rate = (c_lost / total_expected * 100) if total_expected > 0 else 0.0
            
            label = CLASS_NAMES.get(pred, str(pred))
            logits_str = " ".join([f"{val:.2f}" for val in logits])
            
            # 4. Hiển thị UI
            print("\n===================================")
            print(f"CSI ID        : {c_id}")
            print(f"Packets       : {c_packets}")
            print(f"Buffer        : {len(local_buffer)}")
            print(f"Stride        : {STRIDE}")
            print()
            print(f"Lost Packets  : {c_lost}")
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

# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    # Khởi tạo 2 luồng hoàn toàn độc lập
    t_serial = threading.Thread(target=serial_worker, daemon=True)
    t_ai = threading.Thread(target=ai_worker, daemon=True)
    
    t_serial.start()
    t_ai.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Hệ thống] Đã dừng chương trình (Ctrl+C).")
        sys.exit(0)
