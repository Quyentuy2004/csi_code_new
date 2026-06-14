import time
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession("wiflexformer_opset15_sim.onnx")

x = np.random.randn(1,1,52,351).astype(np.float32)

N = 100

start = time.time()

for _ in range(N):
    sess.run(None, {"input": x})

avg_ms = (time.time()-start)*1000/N

print(f"{avg_ms:.2f} ms")
