# Adaptive Robotic Perception Prototype

A lightweight Python computer-vision pipeline that detects household objects in real time, estimates relative distance using pinhole camera geometry, and flags low-confidence detections to trigger multi-angle camera repositioning.

## Motivation
In mobile and domestic robotics, single-viewpoint object detection often fails due to occlusion, lighting glare, or awkward angles. This prototype explores **confidence-based active perception**: logging uncertain predictions (`confidence < 0.65`) so a mobile platform can decide when to adjust its viewing angle before acting.

## Features
- **Real-Time Detection:** Uses YOLOv8-nano (`ultralytics`) and OpenCV for live webcam or video inference.
- **Geometric Depth Approximation:** Estimates object distance (cm) from bounding-box width using pinhole camera projection.
- **Uncertainty Logging:** Flags low-confidence frames (`LOW_CONFIDENCE_REPOSITION`) and exports structured telemetry to `perception_log.csv` using Pandas.

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/HaniyaRidho/adaptive-vision-perception.git](https://github.com/HaniyaRidho/adaptive-vision-perception.git)
   cd adaptive-vision-perception
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script (press q to quit):
   ```bash
   python main.py
   ```
   
 ## Sample Output
 ![Sample Detection Output](sample_output.png)
 
 ## Limitations & Next Steps
- **Monocular Depth Assumption:** Distance estimation assumes a fixed reference object width; future iterations will integrate stereo/depth cameras or monocular depth models.
- **Middleware Integration:** Wrap the perception loop into a ROS 2 node emitting velocity commands when LOW_CONFIDENCE_REPOSITION is triggered.
