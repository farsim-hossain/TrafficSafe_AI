import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict
import torch


class ObjectDetector:
    """
    Object detection using YOLO model from ultralytics.
    """
    
    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the ObjectDetector.
        
        Args:
            model_name (str): YOLO model name or path to model file
            confidence_threshold (float): Minimum confidence threshold for detections
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        
        # COCO dataset class names for common objects
        self.classes = self.model.names
        
        # Filter for road-related objects (cars, buses, trucks, bicycles, pedestrians)
        self.road_objects = {
            'person', 'bicycle', 'car', 'motorcycle', 'bus', 
            'truck', 'traffic light', 'stop sign', 'parking meter', 
            'bench', 'cat', 'dog'
        }
    
    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in a frame.
        
        Args:
            frame (np.ndarray): Input frame
            
        Returns:
            List[Dict]: List of detected objects with bounding boxes, confidence, and class
        """
        # Run YOLO detection
        results = self.model(frame, verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Extract confidence and class
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    # Filter by confidence threshold
                    if conf >= self.confidence_threshold:
                        # Filter by class (only road-related objects)
                        class_name = self.classes[cls]
                        if class_name in self.road_objects:
                            detection = {
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': conf,
                                'class_id': cls,
                                'class_name': class_name,
                                'center': ((x1 + x2) / 2, (y1 + y2) / 2)
                            }
                            detections.append(detection)
        
        return detections
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame for detected objects.
        
        Args:
            frame (np.ndarray): Input frame
            detections (List[Dict]): List of detections from detect_objects method
            
        Returns:
            np.ndarray: Frame with drawn detections
        """
        output_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            conf = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name} {conf:.2f}"
            cv2.putText(output_frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return output_frame


# Example usage
if __name__ == "__main__":
    import os
    from frame_extractor import FrameExtractor
    
    # Initialize object detector
    detector = ObjectDetector(confidence_threshold=0.5)
    
    # Load video file
    video_file = "When My City's Traffic Lights Turn Off __ ViralHog.mp4"
    
    if os.path.exists(video_file):
        extractor = FrameExtractor(video_file)
        
        # Process first 10 frames for demonstration
        frame_count = 0
        for frame_num, frame in extractor.extract_frames(interval=10):
            print(f"Processing frame {frame_num} for object detection...")
            
            # Detect objects in the frame
            detections = detector.detect_objects(frame)
            print(f"Found {len(detections)} objects in frame {frame_num}:")
            for detection in detections:
                print(f"  - {detection['class_name']}: {detection['confidence']:.2f}")
            
            # Draw detections on frame
            frame_with_detections = detector.draw_detections(frame, detections)
            
            # Display the frame with detections (optional)
            cv2.imshow("Object Detection", frame_with_detections)
            
            # Exit on key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
            if frame_count >= 5:  # Just process first 5 frames as example
                break
        
        cv2.destroyAllWindows()
        print("Object detection completed.")
    else:
        print(f"Video file not found: {video_file}")