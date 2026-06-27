import serial
import numpy as np

# Cấu hình cổng Serial (Jetson thường là /dev/ttyACM0 hoặc /dev/ttyTHS1)
SERIAL_PORT = "/dev/ttyACM0"
BAUDRATE = 921600

def test_csi_stream():
    ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.1)
    ser.reset_input_buffer()
    
    print(f"--- Bắt đầu thu dữ liệu từ {SERIAL_PORT} ---")
    
    buffer = bytearray()
    while True:
        if ser.in_waiting > 0:
            buffer.extend(ser.read(ser.in_waiting))
            
            # Tìm header AA BB
            header_idx = buffer.find(b'\xaa\xbb')
            if header_idx != -1:
                # Cần ít nhất 8 byte để đọc chiều dài (Header 2 + ID 4 + Len 2)
                if len(buffer) < header_idx + 8:
                    continue
                
                csi_len = int.from_bytes(buffer[header_idx+6:header_idx+8], byteorder='little')
                total_len = 8 + csi_len
                
                if len(buffer) >= header_idx + total_len:
                    packet = buffer[header_idx:header_idx + total_len]
                    csi_data = np.frombuffer(packet[8:], dtype=np.int8)
                    
                    # --- PHẦN DEBUG ---
                    if len(csi_data) > 0:
                        # In giá trị trung bình để xem nó có thay đổi không
                        print(f"Mean: {np.mean(csi_data):.2f} | Max: {np.max(csi_data)} | Len: {len(csi_data)}")
                    
                    # Xóa gói đã xử lý
                    del buffer[:header_idx + total_len]
                else:
                    # Gói chưa về đủ, chờ thêm
                    continue
            else:
                # Không tìm thấy header, dọn buffer rác
                if len(buffer) > 100:
                    del buffer[:-2]

if __name__ == "__main__":
    test_csi_stream()
