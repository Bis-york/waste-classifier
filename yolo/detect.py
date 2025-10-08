from ultralytics import YOLO

# Load YOLOv12 model
model = YOLO('yolov12x.pt')

# Run detection on an image
results = model('path/to/your/image.jpg')

# Print results
for result in results:
    print(result.boxes)
