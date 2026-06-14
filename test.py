import onnxruntime as ort

sess = ort.InferenceSession("wiflexformer_opset15_sim.onnx")

print("INPUTS")
for x in sess.get_inputs():
    print("name :", x.name)
    print("shape:", x.shape)
    print("type :", x.type)

print("\nOUTPUTS")
for y in sess.get_outputs():
    print("name :", y.name)
    print("shape:", y.shape)
    print("type :", y.type)

