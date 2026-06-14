import cv2
import time

# =========================
# Khởi tạo camera USB
# =========================

# Mở camera tại /dev/video0
cap = cv2.VideoCapture(0)

# Kiểm tra camera có mở thành công hay không
if not cap.isOpened():
    print("Không mở được camera!")
    exit()

# =========================
# Thiết lập thông số camera
# =========================

# Yêu cầu camera xuất video ở độ phân giải 1280x720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Đọc lại độ phân giải thực tế camera đang sử dụng
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Đọc FPS do camera báo cáo
fps = cap.get(cv2.CAP_PROP_FPS)

# Một số camera không trả về FPS hợp lệ
if fps <= 0:
    fps = 17

print(f"Resolution: {width}x{height}")
print(f"FPS: {fps}")

# =========================
# Khởi tạo file video
# =========================

# Tạo tên file theo thời gian hiện tại
# Ví dụ: video_20260610_223000.mp4
filename = "/home/icclab/data-csi/video/" + time.strftime("video_%Y%m%d_%H%M%S.mp4")

# Chọn codec MP4
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

# Tạo đối tượng ghi video
out = cv2.VideoWriter(
    filename,     # tên file
    fourcc,       # codec
    fps,          # FPS lưu video
    (width, height)  # độ phân giải
)

print(f"Recording -> {filename}")
print("Nhấn Ctrl+C để dừng")

# =========================
# Biến thống kê
# =========================

frame_count = 0
start_time = time.time()

# =========================
# Vòng lặp ghi video
# =========================

try:
    while True:

        # Đọc một frame từ camera
        ret, frame = cap.read()

        # Nếu đọc thất bại
        if not ret:
            print("Lỗi đọc frame")
            break

        # Ghi frame vào file video
        out.write(frame)

        # Tăng bộ đếm frame
        frame_count += 1

        # Sau mỗi 100 frame sẽ in thống kê
        if frame_count % 100 == 0:

            elapsed = time.time() - start_time

            # FPS thực tế đang thu được
            real_fps = frame_count / elapsed

            print(
                f"Frames={frame_count} "
                f"Time={elapsed:.1f}s "
                f"FPS={real_fps:.2f}"
            )

# Dừng bằng Ctrl+C
except KeyboardInterrupt:
    print("\nStopping...")

# =========================
# Giải phóng tài nguyên
# =========================

cap.release()
out.release()

# =========================
# Thống kê cuối cùng
# =========================

elapsed = time.time() - start_time

print("\n===== SUMMARY =====")
print(f"File      : {filename}")
print(f"Frames    : {frame_count}")
print(f"Duration  : {elapsed:.2f} s")
print(f"Avg FPS   : {frame_count/elapsed:.2f}")
