import onnxruntime as ort

print("Available providers:")
print(ort.get_available_providers())

sess = ort.InferenceSession("wiflexformer_opset15_sim.onnx")

print("Session providers:")
print(sess.get_providers())
