import numpy as np
from typing import List, Dict, Tuple
import cv2
import math
from collections import defaultdict


class CollisionPredictor:
    """
    Predict potential collisions based on object trajectories.
    """
    
    def __init__(self, 
                 safety_margin: float = 50.0,  # pixels
                 time_horizon: float = 2.0,    # seconds
                 min_velocity: float = 1.0):   # pixels per second
        """
        Initialize the CollisionPredictor.
        
        Args:
            safety_margin (float): Minimum safe distance between objects (in pixels)
            time_horizon (float): Time horizon for collision prediction (in seconds)
            min_velocity (float): Minimum velocity to consider for collision prediction
        """
        self.safety_margin = safety_margin
        self.time_horizon = time_horizon
        self.min_velocity = min_velocity
        
        # Store object history for trajectory analysis
        self.object_history = defaultdict(list)
        self.max_history_length = 10  # Number of frames to keep in history
    
    def update_object_history(self, tracked_objects: List[Dict]):
        """
        Update the history of object positions.
        
        Args:
            tracked_objects (List[Dict]): List of currently tracked objects
        """
        # Clear history for objects not currently tracked
        current_ids = set(obj['id'] for obj in tracked_objects)
        for obj_id in list(self.object_history.keys()):
            if obj_id not in current_ids:
                del self.object_history[obj_id]
        
        # Update history for current objects
        for obj in tracked_objects:
            obj_id = obj['id']
            center = obj['center']
            timestamp = len(self.object_history[obj_id])  # Use index as frame number
            
            # Store position and timestamp
            self.object_history[obj_id].append({
                'position': center,
                'timestamp': timestamp,
                'bbox': obj['bbox']
            })
            
            # Limit history length
            if len(self.object_history[obj_id]) > self.max_history_length:
                self.object_history[obj_id] = self.object_history[obj_id][-self.max_history_length:]
    
    def calculate_velocity(self, obj_id: int) -> Tuple[float, float]:
        """
        Calculate velocity vector for an object based on its history.
        
        Args:
            obj_id (int): Object ID
            
        Returns:
            Tuple[float, float]: Velocity vector (vx, vy) in pixels per frame
        """
        if len(self.object_history[obj_id]) < 2:
            return (0.0, 0.0)
        
        # Get last two positions
        pos2 = self.object_history[obj_id][-1]['position']
        pos1 = self.object_history[obj_id][-2]['position']
        
        # Calculate velocity
        vx = pos2[0] - pos1[0]
        vy = pos2[1] - pos1[1]
        
        return (vx, vy)
    
    def predict_position(self, obj_id: int, steps: int = 1) -> Tuple[float, float]:
        """
        Predict future position of an object.
        
        Args:
            obj_id (int): Object ID
            steps (int): Number of frames into the future
            
        Returns:
            Tuple[float, float]: Predicted position (x, y)
        """
        if len(self.object_history[obj_id]) < 2:
            # If not enough history, return current position
            if len(self.object_history[obj_id]) > 0:
                return self.object_history[obj_id][-1]['position']
            else:
                return (0.0, 0.0)
        
        current_pos = self.object_history[obj_id][-1]['position']
        vx, vy = self.calculate_velocity(obj_id)
        
        # Predict future position
        future_x = current_pos[0] + vx * steps
        future_y = current_pos[1] + vy * steps
        
        return (future_x, future_y)
    
    def distance_between_points(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            p1 (Tuple[float, float]): First point (x, y)
            p2 (Tuple[float, float]): Second point (x, y)
            
        Returns:
            float: Distance between the points
        """
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def check_collision_pair(self, obj1_id: int, obj2_id: int, steps: int = 1) -> Tuple[bool, float, Tuple[float, float]]:
        """
        Check if two objects will collide in the future.
        
        Args:
            obj1_id (int): First object ID
            obj2_id (int): Second object ID
            steps (int): Number of frames into the future
            
        Returns:
            Tuple[bool, float, Tuple[float, float]]: (will_collide, time_to_collision, collision_point)
        """
        # Get predicted positions
        pos1 = self.predict_position(obj1_id, steps)
        pos2 = self.predict_position(obj2_id, steps)
        
        # Calculate distance between predicted positions
        distance = self.distance_between_points(pos1, pos2)
        
        # Check if distance is less than safety margin
        will_collide = distance < self.safety_margin
        
        # Calculate time to collision (approximate)
        time_to_collision = steps  # In frames
        
        collision_point = ((pos1[0] + pos2[0]) / 2, (pos1[1] + pos2[1]) / 2)
        
        return will_collide, time_to_collision, collision_point
    
    def predict_collisions(self, tracked_objects: List[Dict]) -> List[Dict]:
        """
        Predict potential collisions among tracked objects.
        
        Args:
            tracked_objects (List[Dict]): List of currently tracked objects
            
        Returns:
            List[Dict]: List of potential collisions with details
        """
        # Update object history first
        self.update_object_history(tracked_objects)
        
        if len(tracked_objects) < 2:
            return []
        
        # Convert time horizon to number of frames (assuming 30 FPS for estimation)
        fps_estimate = 30
        frames_to_predict = int(self.time_horizon * fps_estimate)
        
        potential_collisions = []
        
        # Check all pairs of objects
        for i in range(len(tracked_objects)):
            for j in range(i + 1, len(tracked_objects)):
                obj1 = tracked_objects[i]
                obj2 = tracked_objects[j]
                
                obj1_id = obj1['id']
                obj2_id = obj2['id']
                
                # Calculate velocities
                v1 = self.calculate_velocity(obj1_id)
                v2 = self.calculate_velocity(obj2_id)
                
                # Calculate speed (magnitude of velocity)
                speed1 = math.sqrt(v1[0]**2 + v1[1]**2)
                speed2 = math.sqrt(v2[0]**2 + v2[1]**2)
                
                # Only predict collisions if both objects are moving significantly
                if speed1 > self.min_velocity or speed2 > self.min_velocity:
                    # Check for collision at different time steps
                    for step in range(1, frames_to_predict + 1):
                        will_collide, time_to_collision, collision_point = self.check_collision_pair(obj1_id, obj2_id, step)
                        
                        if will_collide:
                            collision_info = {
                                'obj1_id': obj1_id,
                                'obj2_id': obj2_id,
                                'obj1_class': obj1.get('class_name', 'unknown'),
                                'obj2_class': obj2.get('class_name', 'unknown'),
                                'collision_point': collision_point,
                                'time_to_collision': time_to_collision / fps_estimate,  # Convert to seconds
                                'step': step,
                                'confidence': min(1.0, self.safety_margin / max(1, self.distance_between_points(
                                    self.predict_position(obj1_id, step),
                                    self.predict_position(obj2_id, step)
                                )))
                            }
                            potential_collisions.append(collision_info)
                            
                            # Only report the first predicted collision for this pair
                            break
        
        # Remove duplicate collisions (same pair predicted at different steps)
        unique_collisions = []
        processed_pairs = set()
        
        for collision in sorted(potential_collisions, key=lambda x: x['step']):
            pair = tuple(sorted([collision['obj1_id'], collision['obj2_id']]))
            if pair not in processed_pairs:
                unique_collisions.append(collision)
                processed_pairs.add(pair)
        
        return unique_collisions


# Example usage
if __name__ == "__main__":
    import os
    from frame_extractor import FrameExtractor
    from object_detector import ObjectDetector
    from object_tracker import SortTracker
    
    # Initialize components
    detector = ObjectDetector(confidence_threshold=0.5)
    tracker = SortTracker(max_age=10, min_hits=3, iou_threshold=0.3)
    predictor = CollisionPredictor(safety_margin=40.0, time_horizon=2.0, min_velocity=2.0)
    
    # Load video file
    video_file = "When My City's Traffic Lights Turn Off __ ViralHog.mp4"
    
    if os.path.exists(video_file):
        extractor = FrameExtractor(video_file)
        
        # Process frames
        frame_num = 0
        for frame_num, frame in extractor.extract_frames(interval=5):  # Process every 5th frame
            print(f"Processing frame {frame_num} for collision prediction...")
            
            # Detect objects in the frame
            detections = detector.detect_objects(frame)
            
            # Update tracking with new detections
            tracked_objects = tracker.update_tracks(detections)
            
            # Predict potential collisions
            potential_collisions = predictor.predict_collisions(tracked_objects)
            
            print(f"Tracked {len(tracked_objects)} objects, found {len(potential_collisions)} potential collisions")
            
            # Draw tracking results on frame
            output_frame = frame.copy()
            
            # Draw bounding boxes for tracked objects
            for obj in tracked_objects:
                x1, y1, x2, y2 = obj['bbox']
                obj_id = obj['id']
                
                # Draw bounding box
                color = (0, 255, 0)  # Green for normal objects
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw ID
                cv2.putText(output_frame, f"ID: {obj_id}", (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw collision warnings
            for collision in potential_collisions:
                pt = (int(collision['collision_point'][0]), int(collision['collision_point'][1]))
                
                # Draw collision point
                cv2.circle(output_frame, pt, 10, (0, 0, 255), 3)  # Red circle
                
                # Draw warning text
                text = f"COLLISION: ID {collision['obj1_id']} & {collision['obj2_id']}"
                cv2.putText(output_frame, text, (pt[0] - 100, pt[1] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Draw time to collision
                time_text = f"Time: {collision['time_to_collision']:.1f}s"
                cv2.putText(output_frame, time_text, (pt[0] - 100, pt[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Display the frame with collision predictions (optional)
            cv2.imshow("Collision Prediction", output_frame)
            
            # Exit on key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("Collision prediction completed.")
    else:
        print(f"Video file not found: {video_file}")