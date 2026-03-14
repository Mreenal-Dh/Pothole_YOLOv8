import cv2
import numpy as np
from ultralytics import YOLO
from road_segmentation import get_road_mask

# Load pothole detection model
model = YOLO("models/best.pt")

# Load image
image = cv2.imread("images/test8.png")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Get road mask
road_mask = get_road_mask(image_rgb)

# Detect potholes
results = model(image)

boxes = results[0].boxes.xyxy.cpu().numpy()

road_area = np.sum(road_mask)

for box in boxes:

    x1,y1,x2,y2 = map(int,box)

    cx = int((x1+x2)/2)
    cy = int((y1+y2)/2)

    if not road_mask[cy,cx]:
        continue

    pothole_area = (x2-x1)*(y2-y1)

    severity = pothole_area / road_area

    if severity < 0.005:
        label="Small"
        color=(0,255,0)

    elif severity < 0.02:
        label="Medium"
        color=(0,165,255)

    else:
        label="Dangerous"
        color=(0,0,255)

    cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
    cv2.putText(image,label,(x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

cv2.imshow("Pothole Detection",image)
cv2.waitKey(0)