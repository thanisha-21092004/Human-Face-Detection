import cv2
import numpy as np
# import winsound
from utils.object_detection import non_max_suppression
import utils
import os


###############THIRD CODE
    
model="deploy.prototxt"
res="res10_300x300_ssd_iter_140000.caffemodel"
# Load the model
net = cv2.dnn.readNetFromCaffe(model,res)

# Read the input image
image = cv2.imread('people2.jpg')
#     a='test.jpg'
# image = cv2.imread(image)

# Resize the image to a fixed size
blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))

# Pass the blob through the networ k to detect faces
net.setInput(blob)
detections = net.forward()

# Loop over the detections
num_faces = 0
for i in range(detections.shape[2]):
          confidence = detections[0, 0, i, 2]
          if confidence > 0.5:  # Confidence threshold
                    num_faces += 1
                    # Extract the bounding box coordinates
                    box = detections[0, 0, i, 3:7] * np.array([image.shape[1], image.shape[0], image.shape[1], image.shape[0]])
                    (startX, startY, endX, endY) = box.astype("int")
                    # Draw the bounding box around the face
                    cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
            

print("Number of People detected:", num_faces)
cv2.putText(image, f'Number of Faces: {num_faces}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

# Display the image with the detected faces
cv2.imshow('Detected Faces', image)
cv2.waitKey(3000)
cv2.destroyAllWindows()

    