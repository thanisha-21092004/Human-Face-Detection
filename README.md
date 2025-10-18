

Human Face Detection Using OpenCV and Deep Learning

Overview

This project detects human faces in images using **OpenCV’s Deep Neural Network (DNN)** module with a **pre-trained Caffe model**. The program loads an image, processes it through a **ResNet10-based Single Shot Detector (SSD)** model, and marks detected faces with bounding boxes. It also displays the total number of faces found.

---

 Features

* Detects multiple human faces in a single image
* Uses a pre-trained deep learning model (`deploy.prototxt` and `.caffemodel`)
* Displays bounding boxes and face count on the image
* Fast and accurate detection using OpenCV DNN

---
 Technologies Used

* **Python 3.x**
* **OpenCV (cv2)**
* **NumPy**
* **Caffe Deep Learning Model**

---

Files in This Project

* `face_detection.py` → Main Python script
* `deploy.prototxt` → Model architecture file
* `res10_300x300_ssd_iter_140000.caffemodel` → Pre-trained Caffe model weights
* `people2.jpg` → Sample input image
* `README.md` → Project documentation

---

 Installation & Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate virtual environment**

   ```bash
   python -m venv venv
   venv\Scripts\activate    # For Windows
   ```

3. **Install required libraries**

   ```bash
   pip install opencv-python numpy
   ```

4. **Run the program**

   ```bash
   python face_detection.py
   ```

---

 Example Output

The script will display the image with green rectangles around detected faces and print:

```
Number of People detected: 3
```

---


