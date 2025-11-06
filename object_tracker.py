import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment
import cv2
from typing import List, Tuple, Dict
import math


class SortTracker:
    """
    SORT (Simple Online and Realtime Tracking) implementation for object tracking.
    """

    def __init__(self, max_age: int = 10, min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Initialize the SortTracker.
        
        Args:
            max_age (int): Maximum number of frames to keep a track without detection
            min_hits (int): Minimum number of detections needed to confirm a track
            iou_threshold (float): Minimum IoU threshold for matching detections to tracks
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.trackers = []
        self.frame_count = 0
        self.next_id = 1
    
    class KalmanBoxTracker:
        """
        Kalman Box Tracker for a single object.
        """
        def __init__(self, bbox: List[float]):
            """
            Initialize the tracker with a bounding box.
            
            Args:
                bbox (List[float]): Bounding box in format [x1, y1, x2, y2]
            """
            # Initialize Kalman filter
            self.kf = KalmanFilter(dim_x=7, dim_z=4)
            
            # State transition matrix
            self.kf.F = np.array([[1, 0, 0, 0, 1, 0, 0],
                                  [0, 1, 0, 0, 0, 1, 0],
                                  [0, 0, 1, 0, 0, 0, 1],
                                  [0, 0, 0, 1, 0, 0, 0],
                                  [0, 0, 0, 0, 1, 0, 0],
                                  [0, 0, 0, 0, 0, 1, 0],
                                  [0, 0, 0, 0, 0, 0, 1]])
            
            # Measurement function
            self.kf.H = np.array([[1, 0, 0, 0, 0, 0, 0],
                                  [0, 1, 0, 0, 0, 0, 0],
                                  [0, 0, 1, 0, 0, 0, 0],
                                  [0, 0, 0, 1, 0, 0, 0]])
            
            # Covariance matrix
            self.kf.P[4:, 4:] *= 1000.0  # Give high uncertainty to velocity
            self.kf.P *= 10.0
            
            # Process noise
            self.kf.Q[-1, -1] *= 0.01
            self.kf.Q[4:, 4:] *= 0.01
            
            # Measurement noise
            self.kf.R[2:, 2:] *= 10.0
            self.kf.R[:2, :2] *= 0.1
            
            # Convert bbox to [x, y, s, r] format (center_x, center_y, scale, aspect_ratio)
            self.kf.x[:4] = self.convert_bbox_to_z(bbox)
            
            self.time_since_update = 0
            self.id = None
            self.hits = 0
            self.hit_streak = 0
            self.age = 0
        
        def convert_bbox_to_z(self, bbox: List[float]) -> np.ndarray:
            """
            Convert bounding box to measurement space [x, y, s, r].
            
            Args:
                bbox (List[float]): Bounding box in format [x1, y1, x2, y2]
                
            Returns:
                np.ndarray: Measurement vector [x, y, s, r]
            """
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            x = bbox[0] + w / 2.0
            y = bbox[1] + h / 2.0
            s = w * h  # scale is area
            r = w / float(h + 1e-6)  # aspect ratio
            return np.array([x, y, s, r]).reshape((4, 1))
        
        def convert_x_to_bbox(self) -> List[float]:
            """
            Convert state vector to bounding box format [x1, y1, x2, y2].
            
            Returns:
                List[float]: Bounding box in format [x1, y1, x2, y2]
            """
            x, y, s, r = self.kf.x[:4].reshape(-1)
            w = np.sqrt(s * r)
            h = s / (w + 1e-6)
            return [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0]
        
        def predict(self) -> np.ndarray:
            """
            Predict the next state.
            
            Returns:
                np.ndarray: Predicted state vector
            """
            if self.kf.x[6] + self.kf.x[2] <= 0:
                self.kf.x[6] *= 0.0
                
            self.kf.predict()
            self.age += 1
            if self.time_since_update > 0:
                self.hit_streak = 0
            self.time_since_update += 1
            return self.kf.x
        
        def update(self, bbox: List[float]):
            """
            Update the tracker with new detection.
            
            Args:
                bbox (List[float]): New bounding box in format [x1, y1, x2, y2]
            """
            self.time_since_update = 0
            self.hits += 1
            self.hit_streak += 1
            self.kf.update(self.convert_bbox_to_z(bbox))
    
    def iou(self, bb_test: List[float], bb_gt: List[float]) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        
        Args:
            bb_test (List[float]): Test bounding box [x1, y1, x2, y2]
            bb_gt (List[float]): Ground truth bounding box [x1, y1, x2, y2]
            
        Returns:
            float: IoU value between 0 and 1
        """
        xx1 = max(bb_test[0], bb_gt[0])
        yy1 = max(bb_test[1], bb_gt[1])
        xx2 = min(bb_test[2], bb_gt[2])
        yy2 = min(bb_test[3], bb_gt[3])
        
        w = max(0., xx2 - xx1)
        h = max(0., yy2 - yy1)
        wh = w * h
        
        area_test = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
        area_gt = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
        
        union = area_test + area_gt - wh
        iou = wh / (union + 1e-6)
        
        return iou
    
    def update_tracks(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracking with new detections and return tracked objects.
        
        Args:
            detections (List[Dict]): List of detected objects from object detector
            
        Returns:
            List[Dict]: List of tracked objects with IDs, bounding boxes, and other info
        """
        self.frame_count += 1
        
        if len(detections) == 0:
            # No detections, update all trackers without measurements
            for tracker in self.trackers:
                tracker.predict()
            self.trackers = [tracker for tracker in self.trackers if tracker.time_since_update <= self.max_age]
            return []
        
        # Get predicted positions from existing trackers
        pred_bboxes = []
        for tracker in self.trackers:
            pos = tracker.predict()
            bbox = tracker.convert_x_to_bbox()
            pred_bboxes.append(bbox)
        
        # Prepare detections for matching
        det_bboxes = [det['bbox'] for det in detections]
        
        # Create IoU matrix
        if len(pred_bboxes) > 0 and len(det_bboxes) > 0:
            iou_matrix = np.zeros((len(pred_bboxes), len(det_bboxes)), dtype=np.float32)
            
            for i, pred_bbox in enumerate(pred_bboxes):
                for j, det_bbox in enumerate(det_bboxes):
                    iou_matrix[i, j] = self.iou(pred_bbox, det_bbox)
        else:
            iou_matrix = np.zeros((len(pred_bboxes), len(det_bboxes)), dtype=np.float32)
        
        # Perform matching using Hungarian algorithm
        if iou_matrix.size > 0:  # Check if matrix is not empty
            matched_indices = linear_sum_assignment(-iou_matrix)
            matched_indices = np.array(list(zip(*matched_indices)))
        else:
            matched_indices = np.empty((0, 2), dtype=int)  # Empty array if no matches possible
        
        # Trackers that were not matched to any detection
        unmatched_trackers = []
        for i in range(len(self.trackers)):
            if i not in matched_indices[:, 0]:
                unmatched_trackers.append(i)
        
        # Detections that were not matched to any tracker
        unmatched_detections = []
        for j in range(len(detections)):
            if j not in matched_indices[:, 1]:
                unmatched_detections.append(j)
        
        # Update matched trackers
        matched_dets = []
        for m in matched_indices:
            tracker_idx, det_idx = m[0], m[1]
            
            if iou_matrix[tracker_idx, det_idx] < self.iou_threshold:
                unmatched_trackers.append(tracker_idx)
                unmatched_detections.append(det_idx)
            else:
                self.trackers[tracker_idx].update(det_bboxes[det_idx])
                matched_dets.append(detections[det_idx])
        
        # Remove trackers that have been unmatched for too long
        self.trackers = [tracker for i, tracker in enumerate(self.trackers) 
                         if i not in unmatched_trackers or tracker.time_since_update <= self.max_age]
        
        # Create new trackers for unmatched detections
        for det_idx in unmatched_detections:
            tracker = self.KalmanBoxTracker(detections[det_idx]['bbox'])
            tracker.id = self.next_id
            self.next_id += 1
            self.trackers.append(tracker)
        
        # Prepare results - only return confirmed tracks
        results = []
        for tracker in self.trackers:
            if tracker.hits >= self.min_hits and tracker.time_since_update <= 1:
                bbox = tracker.convert_x_to_bbox()
                results.append({
                    'bbox': [int(b) for b in bbox],
                    'id': tracker.id,
                    'class_name': detections[0]['class_name'] if matched_dets else 'unknown',  # This is a simplification
                    'center': ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                    'velocity': (tracker.kf.x[4], tracker.kf.x[5])  # x_vel, y_vel
                })
        
        return results


# Example usage
if __name__ == "__main__":
    import os
    from frame_extractor import FrameExtractor
    from object_detector import ObjectDetector
    
    # Initialize components
    detector = ObjectDetector(confidence_threshold=0.5)
    tracker = SortTracker(max_age=10, min_hits=3, iou_threshold=0.3)
    
    # Load video file
    video_file = "When My City's Traffic Lights Turn Off __ ViralHog.mp4"
    
    if os.path.exists(video_file):
        extractor = FrameExtractor(video_file)
        
        # Process frames
        for frame_num, frame in extractor.extract_frames(interval=5):  # Process every 5th frame
            print(f"Processing frame {frame_num} for tracking...")
            
            # Detect objects in the frame
            detections = detector.detect_objects(frame)
            
            # Update tracking with new detections
            tracked_objects = tracker.update_tracks(detections)
            
            print(f"Tracked {len(tracked_objects)} objects in frame {frame_num}")
            
            # Draw tracking results on frame
            output_frame = frame.copy()
            for obj in tracked_objects:
                x1, y1, x2, y2 = obj['bbox']
                obj_id = obj['id']
                
                # Draw bounding box
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Draw ID
                cv2.putText(output_frame, f"ID: {obj_id}", (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Display the frame with tracking (optional)
            cv2.imshow("Object Tracking", output_frame)
            
            # Exit on key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("Object tracking completed.")
    else:
        print(f"Video file not found: {video_file}")