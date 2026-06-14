#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import numpy as np
import onnxruntime as ort
from collections import deque
import time
import multiprocessing as mp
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
# PROCESS 1: SERIAL READER (PRODUCER)
# Chạy trên Core 1, không bao giờ bị AI block
# ==================================================

def serial_reader_process(data_queue, stop_event):
    print("\n[Reader] Opening serial...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
        print("[Reader] Connected:", SERIAL_PORT)
    except Exception as e:
        print("[Reader] Không thể mở Serial:", e)
        stop_event.set()
        return

    while not stop_event.is_set():
        try:
            line = ser.readline()
            if line:
                try:
                    # Ném byte thô thẳng sang Tiến trình 2
                    data_queue.put_nowait(line)
                except mp.queues.Full:
                    pass
        except Exception as e:
            if not stop_event.is_set():
                print("[Reader] Lỗi đọc Serial:", e)

    ser.close()
    print("[Reader] Serial closed.")

# ==================================================
# PROCESS 2: AI & DATA PROCESSING (CONSUMER)
# Chạy trên Core 2, Load model GPU và xử lý dữ liệu
# ==================================================

def create_model_input(buf):
    x = np.array(buf).T
    x = np.expand_dims(x, axis=0)
    x = np.expand_dims(x, axis=0)
    return x.astype(np.float32)

def processor_process(data_queue, stop_event):
    print("\n[AI] Configuring ONNX options...")
    
    # --- ÉP ONNX CHỈ DÙNG 2 NHÂN CPU (DÀNH CHỖ CHO HỆ ĐIỀU HÀNH) ---
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    
    print("\n[AI] Loading ONNX model on GPU ...")
    
    # --- CHỈ DÙNG CUDA (Tránh treo máy do TensorRT biên dịch quá lâu) ---
    providers = [
        ('CUDAExecutionProvider', {
            'device_id': 0,
            'arena_extend_strategy': 'kNextPowerOfTwo',
        }),
        'CPUExecutionProvider',
    ]

    session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=providers)
    print("[AI] Active Providers:", session.get_providers())
    
    # --- WARM-UP GPU (CHẠY RỐT-ĐA 1 LẦN DUY NHẤT) ---
    print("\n[AI] Đang Warm-up GPU (Vui lòng đợi khoảng 10-20 giây)...")
    dummy_input = np.zeros((1, 1, 52, WINDOW_SIZE), dtype=np.float32)
    session.run(None, {"input": dummy_input})
    print("[AI] WARM-UP THÀNH CÔNG! GPU đã sẵn sàng nhận dữ liệu thật.\n")
    
    # --- COMPILE REGEX ĐỂ LẤY ID SIÊU TỐC VÀ CHUẨN XÁC ---
    id_pattern = re.compile(r'CSI_DATA\D*?(\d+)')

    # --- KHỞI TẠO BIẾN CHO VÒNG LẶP ---
    buffer = deque(maxlen=WINDOW_SIZE)
    packet_count = 0
    last_csi_id = -1
    lost_packets = 0
    total_tracked = 0
    stride_counter = 0
    prev_mean = 0.0
    start_time = time.time()

    print("[AI] Start realtime CSI classification...\n")

    while not stop_event.is_set():
        try:
            raw_line = data_queue.get(timeout=0.1)
        except mp.queues.Empty:
            continue

        try:
            # 1. PARSE BẰNG REGEX ĐÃ COMPILE & STRING SLICING
            line_str = raw_line.decode("utf-8", errors="ignore").strip()
            
            idx_csi = line_str.find("CSI_DATA")
            if idx_csi == -1:
                continue

            start_idx = line_str.find('[', idx_csi)
            end_idx = line_str.rfind(']')
            
            if start_idx == -1 or end_idx == -1:
                continue
                
            # Trích xuất ID
            prefix = line_str[:start_idx]
            m = id_pattern.search(prefix)
            csi_id = int(m.group(1)) if m else -1

            # Lấy và dọn dẹp mảng dữ liệu CSI
            csi_str = line_str[start_idx + 1 : end_idx]
            csi_str = csi_str.replace(",,,", ",").replace(",,", ",")
            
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

            # 3. CHẠY AI THEO STRIDE
            stride_counter += 1
            if stride_counter % STRIDE != 0:
                continue

            t0 = time.time()
            model_input = create_model_input(buffer)
            outputs = session.run(None, {"input": model_input})
            logits = outputs[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            softmax = exp_logits / np.sum(exp_logits)
            pred = int(np.argmax(logits))
            inference_time = (time.time() - t0) * 1000

            # 4. STATS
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

            # 5. IN KẾT QUẢ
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
            print(f"Q-Size        : {data_queue.qsize()}")
            print("===================================")

        except Exception as e:
            print("[AI] Lỗi xử lý:", e)

# ==================================================
# MAIN (Khởi tạo Multi-processing)
# ==================================================

if __name__ == "__main__":
    # Yêu cầu bắt buộc trên một số hệ điều hành (Đặc biệt là Linux/Jetson)
    mp.set_start_method('spawn', force=True)

    data_queue = mp.Queue(maxsize=10000)
    stop_event = mp.Event()

    # Khởi tạo 2 tiến trình độc lập
    reader_proc = mp.Process(target=serial_reader_process, args=(data_queue, stop_event))
    ai_proc = mp.Process(target=processor_process, args=(data_queue, stop_event))

    reader_proc.start()
    ai_proc.start()

    try:
        while True:
            time.sleep(0.5)
            if not reader_proc.is_alive() or not ai_proc.is_alive():
                break
    except KeyboardInterrupt:
        print("\nNhận tín hiệu dừng (Ctrl+C)...")
    finally:
        stop_event.set()
        
        # Đổ rác queue để tránh deadlock khi join tiến trình
        while not data_queue.empty():
            try:
                data_queue.get_nowait()
            except:
                break
                
        print("Đang dọn dẹp các tiến trình...")
        reader_proc.join(timeout=2.0)
        ai_proc.join(timeout=2.0)
        
        if reader_proc.is_alive(): reader_proc.terminate()
        if ai_proc.is_alive(): ai_proc.terminate()
        
        print("Đã dừng hoàn toàn.")
        sys.exit(0)
