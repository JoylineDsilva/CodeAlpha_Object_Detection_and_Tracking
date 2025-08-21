import sys
sys.path.append('./yolov5')
sys.path.append('./sort')

import cv2
import torch
import numpy as np
from yolov5.models.common import DetectMultiBackend
from yolov5.utils.augmentations import letterbox
from yolov5.utils.general import non_max_suppression
from yolov5.utils.torch_utils import select_device
from sort import Sort

# COCO class names
names = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
    'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush','paper'
]

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = ((img1_shape[1] - img0_shape[1] * gain) / 2, 
               (img1_shape[0] - img0_shape[0] * gain) / 2)
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    coords[:, :4] = coords[:, :4].clip(min=0)
    return coords

# Initialize model and tracker
device = select_device('')
model = DetectMultiBackend('yolov5s.pt', device=device)
model.eval()
tracker = Sort()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
ret, frame = cap.read()
height, width = frame.shape[:2]
out = cv2.VideoWriter('output.avi', cv2.VideoWriter_fourcc(*'XVID'), 20.0, (width, height))

# Mapping from tracker ID to label
id2label = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img0 = frame.copy()
    img = letterbox(img0, 640, stride=32, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    pred = model(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, 0.4, 0.5, classes=None, agnostic=False)[0]

    dets = []
    temp_labels = []
    if pred is not None and len(pred):
        pred[:, :4] = scale_coords(img.shape[2:], pred[:, :4], frame.shape).round()
        for *xyxy, conf, cls in pred:
            x1, y1, x2, y2 = map(int, xyxy)
            dets.append([x1, y1, x2, y2, conf.item()])
            temp_labels.append(int(cls))

    dets_np = np.array(dets)
    tracks = tracker.update(dets_np)

    # Map tracker ID to label based on IoU matching
    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        best_iou = 0
        best_label = "Unknown"
        for i, det in enumerate(dets):
            iou = (
                max(0, min(x2, det[2]) - max(x1, det[0])) *
                max(0, min(y2, det[3]) - max(y1, det[1]))
            ) / (
                (x2 - x1) * (y2 - y1) +
                (det[2] - det[0]) * (det[3] - det[1]) -
                max(0, min(x2, det[2]) - max(x1, det[0])) *
                max(0, min(y2, det[3]) - max(y1, det[1]))
            )
            if iou > best_iou:
                best_iou = iou
                best_label = names[temp_labels[i]]
        id2label[track_id] = best_label

        label_text = f"{id2label.get(track_id, 'Unknown')} ID: {track_id}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out.write(frame)
    cv2.imshow('Tracking', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
