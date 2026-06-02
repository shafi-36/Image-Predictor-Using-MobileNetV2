import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

# Load pretrained model
model = MobileNetV2(weights='imagenet')

# Open file explorer
root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select Image",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
)

if not file_path:
    print("No image selected")
    exit()

# Read image
img = cv2.imread(file_path)

# Convert BGR → RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize for MobileNetV2
img_resized = cv2.resize(img_rgb, (224, 224))

# Convert to array
img_array = np.array(img_resized)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Preprocess
img_array = preprocess_input(img_array)

# Predict
predictions = model.predict(img_array)

# Top 3 predictions
results = decode_predictions(predictions, top=3)[0]

# Display image
plt.imshow(img_rgb)
plt.axis("off")
plt.show()

print("\nTop Predictions:\n")

for i, (_, label, confidence) in enumerate(results, start=1):
    print(f"{i}. {label} : {confidence*100:.2f}%")