Object Detection Web App

A Flask-based web application for image and real-time webcam object detection using deep learning models.
Users can upload images or use their webcam to detect objects, and the results are displayed with bounding boxes and labels.

Features:

Upload an image and detect objects instantly.

Real-time webcam video streaming with live object detection.

Modern Black & Blue themed UI with responsive design.

Displays detected objects with labels and bounding boxes.

Automatically saves uploaded images in static/uploads/.

object_tracking_project/
│── app.py # Main Flask app
│── requirements.txt # Python dependencies
│── templates/
│ ├── index.html # Upload + webcam start page
│ ├── result.html # Detection results page
│── static/
│ ├── styles.css # Custom styling
│ ├── uploads/ # Uploaded images (auto-created)
│── yolov5/ # YOLOv5 repo (clone here)
│── sort/ # SORT repo (clone here)
---

## 🛠️ Installation  

### 1️⃣ Clone the repository  
```bash
git clone https://github.com/your-username/Object-Detection-WebApp.git
cd Object-Detection-WebApp
2️⃣ Create Virtual Environment (Optional but Recommended)
python -m venv venv
source venv/bin/activate   # On macOS/Linux
venv\Scripts\activate      # On Windows

3️⃣ Install Dependencies
pip install -r requirements.txt
Clone YOLOv5 and SORT inside project folder
# Clone YOLOv5
git clone https://github.com/ultralytics/yolov5.git

# Clone SORT
git clone https://github.com/abewley/sort.git


Make sure both yolov5/ and sort/ folders are inside your object_tracking_project/ directory.


4️⃣ Run the App
python app.py


App will run on:
👉 http://127.0.0.1:5000

📸 Usage
🔹 Upload Image

Go to the Upload Section.

Select an image.

Click Detect.

The app will display detected objects with bounding boxes.

🔹 Real-time Camera Detection

Click on Start Camera.

Live object detection will begin instantly.

🎨 UI Preview

Dark Theme (Black + Blue)

Fancy Buttons for Upload & Detection

Responsive and Dynamic Design

📌 Requirements

Python 3.8+

Flask

OpenCV

NumPy

Pre-trained YOLO/other model for object detection

(Already listed in requirements.txt)
