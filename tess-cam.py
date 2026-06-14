import cv2

cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)

ret, frame = cap.read()

print(ret)

if ret:
    print(frame.shape)

cap.release()
