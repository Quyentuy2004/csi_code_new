import serial

try:
    ser = serial.Serial('/dev/ttyACM0', 921600)
    print("Đã mở cổng. Đang chờ dữ liệu thô từ ESP32...")
    while True:
        data = ser.read(ser.in_waiting or 1)
        if data:
            print(data)
except Exception as e:
    print("Lỗi:", e)
