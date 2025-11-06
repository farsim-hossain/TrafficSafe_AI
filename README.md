# TrafficSafe AI: Advanced Collision Prediction System

A computer vision-based algorithm that analyzes video footage to predict potential collisions between moving objects such as vehicles, pedestrians, and cyclists in real-time.

## Overview

TrafficSafe AI is designed to process video files frame-by-frame to:
- Detect moving objects using YOLO (You Only Look Once) object detection
- Track objects across frames using SORT (Simple Online and Realtime Tracking)
- Predict potential collision points based on object trajectories
- Visualize potential collision zones with bounding boxes and warnings

## Features

- **Real-time Object Detection**: Uses YOLOv8 for accurate detection of vehicles, pedestrians, and other road objects
- **Object Tracking**: Implements SORT algorithm with Kalman filters to track objects across frames
- **Collision Prediction**: Analyzes object trajectories to predict potential collision points
- **Visual Feedback**: Highlights potential collision points with bounding boxes and warning text
- **Modular Architecture**: Separated into distinct modules for maintainability
- **Performance Optimized**: Adapts frame processing rate based on computational load

## Architecture

The algorithm consists of the following modules:

### 1. Frame Extractor (`frame_extractor.py`)
- Extracts frames from video at specified intervals
- Provides video metadata (frame count, FPS, duration)

### 2. Object Detector (`object_detector.py`)
- Uses YOLOv8 for object detection
- Filters for road-related objects (cars, pedestrians, bikes, etc.)
- Outputs bounding boxes, confidence scores, and class labels

### 3. Object Tracker (`object_tracker.py`)
- Implements SORT algorithm for tracking objects across frames
- Uses Kalman filters for position prediction
- Assigns unique IDs to tracked objects

### 4. Collision Predictor (`collision_predictor.py`)
- Analyzes object trajectories and velocities
- Predicts potential collisions using temporal and spatial analysis
- Calculates time to collision and confidence scores

### 5. Visualizer (`collision_visualizer.py`)
- Draws bounding boxes around detected objects
- Highlights potential collision zones
- Displays trajectory lines and collision warnings

### 6. Main Controller (`main_collision_detector.py`)
- Integrates all modules
- Processes videos and generates collision predictions
- Provides statistics and performance metrics

## Requirements

- Python 3.8+
- OpenCV
- NumPy
- PyTorch
- Ultralytics (for YOLO)
- FilterPy (for Kalman filters)
- Scipy
- Matplotlib

## Installation

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install opencv-python numpy scikit-image matplotlib torch torchvision torchaudio ultralytics filterpy lap

# For Jupyter notebook support
pip install jupyter
```

## Usage

### Command Line Usage

```bash
python main_collision_detector.py
```

### Jupyter Notebook Usage

```python
from frame_extractor import FrameExtractor
from object_detector import ObjectDetector
from object_tracker import SortTracker
from collision_predictor import CollisionPredictor
from collision_visualizer import CollisionVisualizer

# Initialize components
detector = VideoCollisionDetector(
    confidence_threshold=0.5,
    safety_margin=40.0,
    time_horizon=2.0,
    min_velocity=2.0
)

# Process video
stats = detector.process_video(
    video_path="your_video.mp4",
    frame_interval=5,
    max_frames=None
)
```

## Parameters

- `confidence_threshold`: Minimum confidence for object detection (0.0-1.0)
- `safety_margin`: Minimum safe distance between objects (in pixels)
- `time_horizon`: Time window for collision prediction (in seconds)
- `min_velocity`: Minimum velocity threshold for collision prediction
- `frame_interval`: Process every Nth frame to balance accuracy and performance

## Output

The algorithm produces:

1. **Real-time visualization**: Annotated video showing:
   - Detected objects with bounding boxes
   - Tracked object IDs
   - Predicted collision zones
   - Time to collision estimates

2. **Statistics**: Summary including:
   - Total frames processed
   - Processing time
   - Number of potential collisions detected
   - Collision confidence scores

3. **Collision frames**: Saved images of frames with detected collisions
4. **Summary plot**: Distribution of collision times and confidence scores

## Performance

- Average processing: ~5 frames per second on standard hardware
- Detection accuracy: Depends on YOLO model used (typically 80%+ for vehicles)
- Collision prediction accuracy: Based on trajectory analysis, improves with more frames

## Applications

- Traffic safety analysis
- Autonomous vehicle collision avoidance
- Traffic monitoring and control
- Insurance risk assessment
- Urban planning and road design

## Limitations

- Accuracy depends on video quality and lighting conditions
- Performance may vary based on computational resources
- Requires training videos with diverse scenarios for optimal performance
- May have difficulty with occluded objects or very distant objects

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- YOLO object detection models from Ultralytics
- SORT tracking algorithm implementation
- OpenCV for computer vision operations
- FilterPy for Kalman filtering