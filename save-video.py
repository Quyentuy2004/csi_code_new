import cv2
import time

cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()

if not ret:
    print("Không đọc được frame")
    exit()

h, w = frame.shape[:2]

out = cv2.VideoWriter(
    "test.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    17,
    (w, h)
)

start = time.time()

while time.time() - start < 10:
    ret, frame = cap.read()

    if not ret:
        break

    out.write(frame)

cap.release()
out.release()

print("Saved test.mp4")
