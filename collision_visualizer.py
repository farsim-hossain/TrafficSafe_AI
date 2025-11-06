import cv2
import numpy as np
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import os


class CollisionVisualizer:
    """
    Visualize collision predictions on video frames.
    """
    
    def __init__(self, 
                 collision_radius: int = 15,
                 collision_color: Tuple[int, int, int] = (0, 0, 255),  # Red
                 trajectory_color: Tuple[int, int, int] = (255, 165, 0),  # Orange
                 danger_zone_color: Tuple[int, int, int] = (0, 255, 255)):  # Yellow
        """
        Initialize the CollisionVisualizer.
        
        Args:
            collision_radius (int): Radius for collision point visualization
            collision_color (Tuple[int, int, int]): BGR color for collision points
            trajectory_color (Tuple[int, int, int]): BGR color for trajectories
            danger_zone_color (Tuple[int, int, int]): BGR color for danger zones
        """
        self.collision_radius = collision_radius
        self.collision_color = collision_color
        self.trajectory_color = trajectory_color
        self.danger_zone_color = danger_zone_color
    
    def draw_collision_prediction(self, 
                                 frame: np.ndarray, 
                                 tracked_objects: List[Dict], 
                                 potential_collisions: List[Dict]) -> np.ndarray:
        """
        Draw collision predictions on a frame.
        
        Args:
            frame (np.ndarray): Input frame
            tracked_objects (List[Dict]): List of currently tracked objects
            potential_collisions (List[Dict]): List of potential collisions
            
        Returns:
            np.ndarray: Frame with collision visualizations
        """
        output_frame = frame.copy()
        
        # Draw danger zones around objects with potential collisions
        for collision in potential_collisions:
            # Draw danger zone around collision point
            center = (int(collision['collision_point'][0]), int(collision['collision_point'][1]))
            cv2.circle(output_frame, center, 50, self.danger_zone_color, 2)
            
            # Draw line connecting the two potentially colliding objects
            obj1_pos = self._get_object_center(collision['obj1_id'], tracked_objects)
            obj2_pos = self._get_object_center(collision['obj2_id'], tracked_objects)
            
            if obj1_pos and obj2_pos:
                cv2.line(output_frame, 
                        (int(obj1_pos[0]), int(obj1_pos[1])), 
                        (int(obj2_pos[0]), int(obj2_pos[1])), 
                        self.danger_zone_color, 2)
        
        # Draw tracked objects with different colors based on collision risk
        for obj in tracked_objects:
            x1, y1, x2, y2 = obj['bbox']
            obj_id = obj['id']
            
            # Check if this object is involved in any collision
            involved_in_collision = any(
                collision['obj1_id'] == obj_id or collision['obj2_id'] == obj_id
                for collision in potential_collisions
            )
            
            # Choose color based on collision risk
            color = self.collision_color if involved_in_collision else (0, 255, 0)  # Red if at risk, green otherwise
            thickness = 3 if involved_in_collision else 2  # Thicker if at risk
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw ID
            id_text = f"ID: {obj_id}"
            text_size = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(output_frame, (x1, y1 - text_size[1] - 10), (x1 + text_size[0], y1), color, -1)
            cv2.putText(output_frame, id_text, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw collision points and details
        for i, collision in enumerate(potential_collisions):
            center = (int(collision['collision_point'][0]), int(collision['collision_point'][1]))
            
            # Draw collision point
            cv2.circle(output_frame, center, self.collision_radius, self.collision_color, 2)
            
            # Draw collision indicator
            cv2.line(output_frame, 
                    (center[0] - self.collision_radius, center[1] - self.collision_radius),
                    (center[0] + self.collision_radius, center[1] + self.collision_radius),
                    self.collision_color, 2)
            cv2.line(output_frame, 
                    (center[0] + self.collision_radius, center[1] - self.collision_radius),
                    (center[0] - self.collision_radius, center[1] + self.collision_radius),
                    self.collision_color, 2)
            
            # Draw collision details
            details = [
                f"COLLISION {i+1}:",
                f"Objects: {collision['obj1_id']} & {collision['obj2_id']}",
                f"Type: {collision['obj1_class']} & {collision['obj2_class']}",
                f"Time: {collision['time_to_collision']:.1f}s"
            ]
            
            # Draw background for text
            text_height = 20
            for j, detail in enumerate(details):
                y_pos = center[1] + 30 + j * text_height
                text_size = cv2.getTextSize(detail, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(output_frame, 
                             (center[0] - text_size[0]//2 - 5, y_pos - text_size[1] - 5),
                             (center[0] + text_size[0]//2 + 5, y_pos + 5),
                             (0, 0, 0), -1)
            
            # Draw text
            for j, detail in enumerate(details):
                y_pos = center[1] + 30 + j * text_height
                cv2.putText(output_frame, detail, (center[0] - len(detail) * 5, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.collision_color, 2)
        
        return output_frame
    
    def draw_trajectories(self, 
                         frame: np.ndarray, 
                         object_history: Dict, 
                         max_history: int = 10) -> np.ndarray:
        """
        Draw object trajectories on the frame.
        
        Args:
            frame (np.ndarray): Input frame
            object_history (Dict): History of object positions
            max_history (int): Maximum history length to visualize
            
        Returns:
            np.ndarray: Frame with trajectory visualization
        """
        output_frame = frame.copy()
        
        for obj_id, history in object_history.items():
            if len(history) < 2:
                continue
            
            # Only use the last max_history points
            history = history[-max_history:]
            
            # Draw trajectory line
            for i in range(1, len(history)):
                pt1 = (int(history[i-1]['position'][0]), int(history[i-1]['position'][1]))
                pt2 = (int(history[i]['position'][0]), int(history[i]['position'][1]))
                
                # Draw line with decreasing opacity for older points
                alpha = i / len(history)
                color = tuple(int(c * alpha) for c in self.trajectory_color)
                
                cv2.line(output_frame, pt1, pt2, color, 2)
            
            # Draw current position
            current_pos = history[-1]['position']
            cv2.circle(output_frame, (int(current_pos[0]), int(current_pos[1])), 
                      5, self.trajectory_color, -1)
        
        return output_frame
    
    def _get_object_center(self, obj_id: int, tracked_objects: List[Dict]) -> Tuple[float, float]:
        """
        Get the center position of an object by ID.
        
        Args:
            obj_id (int): Object ID
            tracked_objects (List[Dict]): List of tracked objects
            
        Returns:
            Tuple[float, float]: Center position (x, y) or None if not found
        """
        for obj in tracked_objects:
            if obj['id'] == obj_id:
                return obj['center']
        return None
    
    def create_collision_summary_plot(self, 
                                    collision_data: List[Dict], 
                                    output_path: str = "collision_summary.png"):
        """
        Create a summary plot of collision data.
        
        Args:
            collision_data (List[Dict]): List of collision data
            output_path (str): Path to save the plot
        """
        if not collision_data:
            print("No collision data to plot.")
            return
        
        # Prepare data for plotting
        times = [collision['time_to_collision'] for collision in collision_data]
        confidences = [collision['confidence'] for collision in collision_data]
        
        # Create the plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Time to collision
        ax1.hist(times, bins=20, color='red', alpha=0.7)
        ax1.set_xlabel('Time to Collision (seconds)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Distribution of Time to Collision')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Confidence distribution
        ax2.hist(confidences, bins=20, color='orange', alpha=0.7)
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Collision Confidence')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        
        print(f"Collision summary plot saved to {output_path}")
    
    def save_frame_with_collisions(self, 
                                 frame: np.ndarray, 
                                 tracked_objects: List[Dict], 
                                 potential_collisions: List[Dict], 
                                 frame_number: int, 
                                 output_dir: str = "collision_frames"):
        """
        Save a frame with collision visualizations.
        
        Args:
            frame (np.ndarray): Input frame
            tracked_objects (List[Dict]): List of tracked objects
            potential_collisions (List[Dict]): List of potential collisions
            frame_number (int): Frame number for naming
            output_dir (str): Directory to save frames
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Draw collision predictions on the frame
        annotated_frame = self.draw_collision_prediction(frame, tracked_objects, potential_collisions)
        
        # Save the frame
        filename = os.path.join(output_dir, f"collision_frame_{frame_number:06d}.jpg")
        cv2.imwrite(filename, annotated_frame)
        
        print(f"Saved collision frame: {filename}")


# Example usage
if __name__ == "__main__":
    import os
    from frame_extractor import FrameExtractor
    from object_detector import ObjectDetector
    from object_tracker import SortTracker
    from collision_predictor import CollisionPredictor
    
    # Initialize components
    detector = ObjectDetector(confidence_threshold=0.5)
    tracker = SortTracker(max_age=10, min_hits=3, iou_threshold=0.3)
    predictor = CollisionPredictor(safety_margin=40.0, time_horizon=2.0, min_velocity=2.0)
    visualizer = CollisionVisualizer()
    
    # Load video file
    video_file = "When My City's Traffic Lights Turn Off __ ViralHog.mp4"
    
    if os.path.exists(video_file):
        extractor = FrameExtractor(video_file)
        
        # Process frames
        frame_num = 0
        for frame_num, frame in extractor.extract_frames(interval=5):  # Process every 5th frame
            print(f"Processing frame {frame_num} for visualization...")
            
            # Detect objects in the frame
            detections = detector.detect_objects(frame)
            
            # Update tracking with new detections
            tracked_objects = tracker.update_tracks(detections)
            
            # Predict potential collisions
            potential_collisions = predictor.predict_collisions(tracked_objects)
            
            print(f"Tracked {len(tracked_objects)} objects, found {len(potential_collisions)} potential collisions")
            
            # Draw collision predictions on frame
            annotated_frame = visualizer.draw_collision_prediction(frame, tracked_objects, potential_collisions)
            
            # Draw trajectories on frame
            annotated_frame = visualizer.draw_trajectories(annotated_frame, predictor.object_history)
            
            # Display the frame with visualizations (optional)
            cv2.imshow("Collision Visualization", annotated_frame)
            
            # Save frame with collisions
            if len(potential_collisions) > 0:
                visualizer.save_frame_with_collisions(
                    frame, tracked_objects, potential_collisions, frame_num
                )
            
            # Exit on key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Create summary plot if there were any collisions
        if frame_num > 0:  # If we processed at least one frame
            # For the example, we'll just create a sample visualization
            # In a real scenario, we'd collect all collision data across frames
            sample_collisions = []
            for frame_num, frame in extractor.extract_frames(interval=20):  # Sample every 20th frame
                detections = detector.detect_objects(frame)
                tracked_objects = tracker.update_tracks(detections)
                frame_collisions = predictor.predict_collisions(tracked_objects)
                sample_collisions.extend(frame_collisions)
                if len(sample_collisions) >= 20:  # Limit for demo
                    break
            
            if sample_collisions:
                visualizer.create_collision_summary_plot(sample_collisions)
        
        cv2.destroyAllWindows()
        print("Visualization completed.")
    else:
        print(f"Video file not found: {video_file}")