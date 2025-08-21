import cv2
import torch

model = torch.hub.load('yolov5', 'yolov5s', source='local')
cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            results = model(frame)
            results.render()
            _, buffer = cv2.imencode('.jpg', results.ims[0])
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
