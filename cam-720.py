import cv2

cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("width =", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("height =", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

ret, frame = cap.read()

print("ret =", ret)

if ret:
    print("shape =", frame.shape)

cap.release()
