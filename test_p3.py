# test_p3.py
from modules.violence_detector_p3 import P3ViolenceDetector

p3 = P3ViolenceDetector(model_dir="training/")
print("P3 loaded successfully. Threshold:", p3.threshold)

result = p3.predict("mmaction2/demo/demo.mp4")
print("Result (demo.mp4):", result)

result2 = p3.predict("mmaction2/tests/data/test.mp4")
print("Result (test.mp4):", result2)