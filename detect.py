# detect.py
import torch
import os
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms

# Load model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)

def detect_objects_in_image(image_path):
    # Run inference
    results = model(image_path)
    
    # Save the result image
    output_dir = 'static/uploads'
    output_path = os.path.join(output_dir, 'result_' + os.path.basename(image_path))
    results.save(save_dir=output_dir)

    # Get detected labels
    labels = results.pandas().xyxy[0]['name'].tolist()  # List of object names

    return output_path, labels
