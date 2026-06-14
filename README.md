Dưới đây là bản thảo file **`README.md`** được thiết kế chuẩn mực dành cho thư mục `code-csi` của bạn.

Thay vì liệt kê theo thứ tự bảng chữ cái một cách nhàm chán, mình đã gom nhóm các file lại theo **chức năng logic** dựa trên toàn bộ quá trình phát triển dự án của bạn (từ lúc thu thập dữ liệu thô, test camera, debug mô hình, cho đến các phiên bản tối ưu luồng nhị phân cuối cùng). Bạn có thể copy toàn bộ nội dung dưới đây và lưu thành file `README.md`.

---

# Dự Án Nhận Dạng Hành Vi Thông Qua Sóng Wi-Fi (CSI Sensing) trên Jetson Nano

Thư mục `code-csi` chứa toàn bộ mã nguồn phục vụ việc thu thập Channel State Information (CSI) từ vi điều khiển ESP32, đồng bộ với dữ liệu Video, và chạy các mô hình AI (Transformer) thời gian thực trên GPU của Jetson Nano.

## 📂 Cấu trúc mã nguồn

### 1. Module Chạy AI Thời Gian Thực (Real-time Inference)

Đây là các script lõi dùng để đọc dữ liệu từ ESP32 và đẩy vào mô hình AI để dự đoán.

* **`test_class_22.py`**: **(✨ PHIÊN BẢN CHÍNH THỨC / PRODUCTION-READY)** Tích hợp thuật toán đọc giao thức Nhị phân (Binary) siêu tốc, bộ đệm OS 1MB, chống tràn bộ nhớ (Fake Header Bloat) và phân bổ GPU CUDA. Đạt tốc độ ổn định ~95-100 pkt/s.
* **`test_class_1.py` đến `test_class_21.py**`: Các phiên bản lịch sử ghi nhận quá trình tối ưu hóa hệ thống (từ lúc chạy đơn luồng, dùng giao tiếp chuỗi String, cho đến lúc chuyển sang đa luồng và nhị phân).
* **`test_class_que_thread.py`** & **`test_class3_que_thread.py`**: Các bản thử nghiệm cấu trúc Queue cho hệ thống đa tiến trình (Multithreading).
* **`realtime_detect.py`** & **`realtime_detect1.py`**: Các mã nguồn chạy test giao diện/logic nhận diện nguyên bản.
* **`realtime_csi_classifier.py`**: Khung chương trình tổng quát để phân loại CSI theo thời gian thực.

### 2. Module Thu Thập Dữ Liệu & Ghi Hình (Dataset Collection)

Các kịch bản dùng để xây dựng bộ dataset riêng, đồng bộ giữa sóng vô tuyến và hình ảnh.

* **`cam-720.py`**, **`test-cam.py`**, **`tess-cam.py`**: Các script khởi tạo và test độ phân giải/FPS của Camera gắn trên Jetson Nano.
* **`save-video.py`**, **`test-save-video.py`**: Test thuật toán ghi hình và nén video (`.avi`/`.mp4`) bằng OpenCV.
* **`test.mp4`**: File video nén được tạo ra trong quá trình test camera.

### 3. Module Xử Lý Dữ Liệu Thô (Raw Data Logging)

Dùng để kiểm tra phần cứng hoặc thu thập dữ liệu mà không chạy AI.

* **`collect_raw.py`**: Script thu thập chuỗi CSI thô từ cổng Serial.
* **`csi_logger.py`**: Module chuyên dụng để ghi log dữ liệu CSI vào file hệ thống.
* **`test_serial.py`**: Công cụ chẩn đoán nhanh để xem cổng USB có đang nhận dữ liệu từ ESP32 hay không.
* **`raw2csv.py`**: Script chuyển đổi dữ liệu thô (raw) sang định dạng bảng tính CSV để phân tích bằng Pandas/MATLAB.

### 4. Module Gỡ Lỗi & Chẩn Đoán AI (Model Debugging)

* **`debug_model.py`**, **`debug_forward.py`**, **`debug_stem.py`**: Các kịch bản bóc tách từng lớp (layer) của mô hình Transformer để kiểm tra luồng Tensor đi qua có bị sai lệch kích thước hay tràn bộ nhớ (NaN) không.
* **`test_model.py`**, **`test_inference.py`**, **`test_infer.py`**, **`test_infer_gpu.py`**: Dùng để test chay (dummy data) xem mô hình ONNX/PyTorch có load thành công lên GPU CUDA hay không.
* **`time_benk.py`**: Kịch bản Benchmark để đo lường chính xác tốc độ Inference (độ trễ ms) của Jetson Nano.

### 5. Khối Lượng Trọng Số & Kiến Trúc AI (Weights & Models)

* **`models/`**: Thư mục chứa các trọng số phụ hoặc cấu trúc mạng lưới (nếu có).
* **`wiflexformer.py`**: Chứa định nghĩa kiến trúc mạng WiFlexFormer (PyTorch class).
* **`modelBestValF1.pth`**: Trọng số mô hình PyTorch tốt nhất (được lưu sau quá trình Train).
* **`wiflexformer.onnx`**: Mô hình đã được xuất sang định dạng đồ thị ONNX.
* **`wiflexformer_sim.onnx`** & **`wiflexformer_opset15_sim.onnx`**: Các phiên bản ONNX đã được tối ưu hóa (Simplified) và ép Opset 15 để tương thích tốt nhất với bộ thư viện onnxruntime trên chip ARM64.

### 6. Thư Viện Cài Đặt Cục Bộ (Dependencies)

Do Jetson Nano chạy kiến trúc ARM64 (aarch64), các thư viện AI phải được biên dịch riêng. Đây là các file cài đặt gốc (`.whl`):

* **`onnxruntime_gpu-1.11.0-cp36-cp36m-linux_aarch64.whl`**: Engine chạy ONNX trên GPU.
* **`torch-1.11.0a0+17540c5+nv22.01-cp36-cp36m-linux_aarch64.whl`**: PyTorch do NVIDIA biên dịch riêng cho Jetson.

### 7. File Rác / Backup (Nên Dọn Dẹp)

Các file có đuôi `.save`, `.save.1` là do trình soạn thảo Nano tự động tạo ra khi chương trình bị đóng đột ngột.

* `test_class3_que_thread.py.save`, `test_class3_que_thread.py.save.1`, `test-save-video.py.save`, `raw2csv.py.save`.

---

## 🚀 Hướng Dẫn Sử Dụng Nhanh (Quickstart)

Để khởi chạy hệ thống nhận diện thời gian thực phiên bản tốt nhất (đã fix toàn bộ lỗi kẹt bộ đệm và tối ưu tài nguyên), sử dụng lệnh sau:

```bash
sudo -E nice -n -20 python3 test_class_22.py

```

**Lưu ý phần cứng ESP32 (Transmitter):**
Đảm bảo ESP32 phát đã được cấu hình:

1. `configTICK_RATE_HZ = 1000` (FreeRTOS)
2. `ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));` (Tắt Power Save)
3. Cài đặt mức delay 7ms - 8ms để đạt tốc độ nhận tối ưu ~95 - 115 pkt/s trên Jetson Nano.
