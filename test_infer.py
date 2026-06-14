import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession("wiflexformer_opset15_sim.onnx")

x = np.random.randn(1,1,52,351).astype(np.float32)

y = sess.run(None, {"input": x})

print(y[0])
print(y[0].shape)
