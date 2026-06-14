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

REAL_IDX = np.array([sc * 2 for sc in VALID_SUBCARRIERS])
IMAG_IDX = np.array([sc * 2 - 1 for sc in VALID_SUBCARRIERS])

CLASS_NAMES = {
    0: "Class_0",
    1: "Class_1",
    2: "Class_2"
}

# ==================================================
# VÙNG NHỚ DÙNG CHUNG (SHARED MEMORY)
# ==================================================

shared_buffer = deque(maxlen=WINDOW_SIZE)

shared_stats = {
    "csi_id": -1,
    "packet_count": 0,
    "lost_packets": 0,
    "total_tracked": 0,
    "last_id": -1
}

latest_ai_result = {}
data_lock = threading.Lock()

# ==================================================
# THREAD 1: TRẠM THU (ĐỌC BYTE THÔ SIÊU NHẸ CPU)
# ==================================================

# ==================================================
# THREAD 1: TRẠM THU (ĐỌC BINARY NGUYÊN THỦY - 0% LOSS)
# ==================================================

# ==================================================
# THREAD 1: TRẠM THU (TỐI ƯU CẤP ĐỘ NHÂN OS - OS KERNEL)
# ==================================================

def serial_worker():
    try:
        # Thêm timeout=0.1 để tránh kẹt vĩnh viễn
        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.1)
        
        # 1. ÉP HỆ ĐIỀU HÀNH CẤP 1MB BỘ ĐỆM CHO CỔNG USB (CHỐNG TRÀN TUYỆT ĐỐI)
        try:
            ser.set_buffer_size(rx_size=1048576) 
        except:
            pass # Bỏ qua nếu OS không hỗ trợ lệnh này
            
    except Exception as e:
        print("[Trạm Thu] Lỗi mở cổng:", e)
        return

    id_pattern = re.compile(b'CSI_DATA\D*?(\d+)')
    raw_bytes = b''
    
    while True:
        try:
            # 2. BÍ QUYẾT CHỐNG SLEEP LAG:
            # Nếu in_waiting > 0: đọc tất cả ngay lập tức.
            # Nếu in_waiting == 0: ser.read(1) sẽ block ở tầng C/C++ của OS chờ byte đầu tiên, 
            # KHÔNG dùng time.sleep() của Python nữa!
            chunk = ser.read(ser.in_waiting or 1)
            
            if chunk:
                raw_bytes += chunk
                
                if b'\n' in raw_bytes:
                    lines = raw_bytes.split(b'\n')
                    raw_bytes = lines.pop() 
                    
                    for line in lines:
                        if not line: continue
                        
                        idx_csi = line.find(b"CSI_DATA")
                        if idx_csi == -1: continue

                        start_idx = line.find(b'[', idx_csi)
                        end_idx = line.rfind(b']')
                        if start_idx == -1 or end_idx == -1: continue

                        prefix = line[:start_idx]
                        m = id_pattern.search(prefix)
                        csi_id = int(m.group(1)) if m else -1

                        # Xử lý trực tiếp trên Byte, không cần decode text
                        csi_bytes = line[start_idx + 1 : end_idx]
                        csi_bytes = csi_bytes.replace(b",,,", b",").replace(b",,", b",")
                        
                        raw_values = np.fromstring(csi_bytes, sep=',', dtype=np.float32)
                        if len(raw_values) < 118: continue

                        # Ép Float32 chống tràn NaN
                        real_parts = raw_values[REAL_IDX].astype(np.float32)
                        imag_parts = raw_values[IMAG_IDX].astype(np.float32)
                        amp = np.sqrt(real_parts**2 + imag_parts**2)
                        
                        if len(amp) != 52: continue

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
        except Exception:
            break

# ==================================================
# THREAD 2: TRẠM AI (CHẠY BẰNG GPU CUDA)
# ==================================================

def create_model_input(buf):
    x = np.array(buf).T
    x = np.expand_dims(x, axis=0)
    x = np.expand_dims(x, axis=0)
    return x.astype(np.float32)

def ai_worker():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 # Giải phóng hoàn toàn nhân CPU
    opts.inter_op_num_threads = 1
    
    # KHỞI TẠO GPU CUDA
    providers = [
        ('CUDAExecutionProvider', {
            'device_id': 0,
            'arena_extend_strategy': 'kNextPowerOfTwo',
        }),
        'CPUExecutionProvider',
    ]
    
    print("\n[HỆ THỐNG] Đang kết nối với GPU CUDA...")
    session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=providers)
    
    # WARM-UP GPU (CỰC KỲ QUAN TRỌNG ĐỂ KHÔNG BỊ RỚT GÓI LÚC MỚI BẬT)
    print("[HỆ THỐNG] Đang làm nóng GPU (Warm-up)... Vui lòng đợi 10-15s")
    dummy_input = np.zeros((1, 1, 52, WINDOW_SIZE), dtype=np.float32)
    session.run(None, {"input": dummy_input})
    
    print("==================================================")
    print("[HỆ THỐNG] ĐÃ KHỞI ĐỘNG CHẾ ĐỘ IM LẶNG (SILENT MODE)")
    print(">>> AI đang chạy trên GPU. Thu thập dữ liệu ngầm...")
    print(">>> Bấm tổ hợp phím [Ctrl + C] để dừng và xem Báo cáo.")
    print("==================================================\n")
    
    last_inference_packets = 0
    
    while True:
        time.sleep(0.005) 
        
        with data_lock:
            current_packets = shared_stats["packet_count"]
            buf_len = len(shared_buffer)
            
        if buf_len < WINDOW_SIZE:
            continue
            
        if current_packets - last_inference_packets >= STRIDE:
            
            with data_lock:
                local_buffer = list(shared_buffer)
                
            last_inference_packets = current_packets
            
            t0 = time.time()
            model_input = create_model_input(local_buffer)
            outputs = session.run(None, {"input": model_input})
            logits = outputs[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            softmax = exp_logits / np.sum(exp_logits)
            pred = int(np.argmax(logits))
            inference_time = (time.time() - t0) * 1000
            
            global latest_ai_result
            latest_ai_result = {
                "logits": logits,
                "softmax": softmax,
                "pred": pred,
                "inference_time": inference_time
            }

# ==================================================
# BÁO CÁO TỔNG KẾT
# ==================================================

def print_final_summary(start_time):
    print("\n\n===================================")
    print("        BÁO CÁO TỔNG KẾT           ")
    print("===================================")
    
    elapsed = time.time() - start_time
    
    with data_lock:
        c_packets = shared_stats["packet_count"]
        c_lost = shared_stats["lost_packets"]
        c_tracked = shared_stats["total_tracked"]
        c_id = shared_stats["csi_id"]
        local_buffer = list(shared_buffer)

    total_expected = c_tracked + c_lost
    loss_rate = (c_lost / total_expected * 100) if total_expected > 0 else 0.0
    csi_rate = (c_packets / elapsed) if elapsed > 0 else 0.0
    
    np_buf = np.array(local_buffer) if local_buffer else np.zeros(1)
    c_mean = float(np.mean(np_buf))
    c_std = float(np.std(np_buf))
    c_min = float(np.min(np_buf))
    c_max = float(np.max(np_buf))

    print(f"Thời gian test: {elapsed:.1f} giây")
    print(f"CSI ID cuối   : {c_id}")
    print(f"Packets thu đc: {c_packets}")
    print(f"Stride        : {STRIDE}")
    print()
    print(f"Lost Packets  : {c_lost}")
    print(f"Loss Rate     : {loss_rate:.2f}%")
    print()
    print(f"CSI Rate      : {csi_rate:.1f} pkt/s")
    print()
    print(f"Mean          : {c_mean:.3f}")
    print(f"Std           : {c_std:.3f}")
    print(f"Min           : {c_min:.3f}")
    print(f"Max           : {c_max:.3f}")
    print()
    
    if latest_ai_result:
        pred = latest_ai_result["pred"]
        label = CLASS_NAMES.get(pred, str(pred))
        logits_str = " ".join([f"{val:.2f}" for val in latest_ai_result["logits"]])
        
        print(f"Prediction    : {label}")
        print(f"Class ID      : {pred}")
        print()
        print(f"LOGITS        : [{logits_str}]")
        print()
        for i, prob in enumerate(latest_ai_result["softmax"]):
            print(f"Class {i}: {prob * 100:.2f}%")
        print()
        print(f"Inference cuối: {latest_ai_result['inference_time']:.2f} ms")
    else:
        print("[AI] Chưa kịp chạy Inference nào.")
        
    print("===================================\n")

# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    t_serial = threading.Thread(target=serial_worker, daemon=True)
    t_ai = threading.Thread(target=ai_worker, daemon=True)
    
    main_start_time = time.time()
    
    t_serial.start()
    t_ai.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print_final_summary(main_start_time)
        sys.exit(0)
