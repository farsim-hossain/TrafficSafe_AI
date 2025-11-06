"""
Main module to run the video collision detection algorithm.
This combines all the components: frame extraction, object detection, tracking, 
collision prediction, and visualization.
"""
import cv2
import os
from typing import List, Dict
import time

from frame_extractor import FrameExtractor
from object_detector import ObjectDetector
from object_tracker import SortTracker
from collision_predictor import CollisionPredictor
from collision_visualizer import CollisionVisualizer


class VideoCollisionDetector:
    """
    Main class that combines all components for video collision detection.
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.5,
                 safety_margin: float = 40.0,
                 time_horizon: float = 2.0,
                 min_velocity: float = 2.0):
        """
        Initialize the VideoCollisionDetector.
        
        Args:
            confidence_threshold (float): Minimum confidence for object detection
            safety_margin (float): Minimum safe distance between objects (pixels)
            time_horizon (float): Time horizon for collision prediction (seconds)
            min_velocity (float): Minimum velocity to consider for collision prediction
        """
        self.detector = ObjectDetector(confidence_threshold=confidence_threshold)
        self.tracker = SortTracker(max_age=10, min_hits=3, iou_threshold=0.3)
        self.predictor = CollisionPredictor(
            safety_margin=safety_margin,
            time_horizon=time_horizon,
            min_velocity=min_velocity
        )
        self.visualizer = CollisionVisualizer()
        
        # Stats for performance monitoring
        self.frame_count = 0
        self.total_processing_time = 0.0
        self.collision_count = 0
        self.all_collisions = []
    
    def process_video(self, 
                     video_path: str, 
                     frame_interval: int = 5, 
                     output_path: str = None,
                     save_collision_frames: bool = True) -> Dict:
        """
        Process a video file to detect potential collisions.
        
        Args:
            video_path (str): Path to the input video file
            frame_interval (int): Process every Nth frame
            output_path (str): Path to save the output video (optional)
            save_collision_frames (bool): Whether to save frames with collisions
            
        Returns:
            Dict: Processing statistics
        """
        print(f"Starting video collision detection on: {video_path}")
        print(f"Frame interval: {frame_interval}")
        
        # Initialize video capture for output if needed
        output_cap = None
        if output_path:
            # Get original video properties
            temp_cap = cv2.VideoCapture(video_path)
            fps = int(temp_cap.get(cv2.CAP_PROP_FPS))
            width = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            temp_cap.release()
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_cap = cv2.VideoWriter(output_path, fourcc, fps//frame_interval, (width, height))
        
        # Initialize frame extractor
        extractor = FrameExtractor(video_path)
        
        # Process each frame
        for frame_num, frame in extractor.extract_frames(interval=frame_interval):
            start_time = time.time()
            
            # Detect objects in the frame
            detections = self.detector.detect_objects(frame)
            
            # Update tracking with new detections
            tracked_objects = self.tracker.update_tracks(detections)
            
            # Predict potential collisions
            potential_collisions = self.predictor.predict_collisions(tracked_objects)
            
            # Store collisions for summary
            self.all_collisions.extend(potential_collisions)
            
            # Update stats
            self.collision_count += len(potential_collisions)
            
            # Draw collision predictions on frame
            annotated_frame = self.visualizer.draw_collision_prediction(
                frame, tracked_objects, potential_collisions
            )
            
            # Draw trajectories on frame
            annotated_frame = self.visualizer.draw_trajectories(
                annotated_frame, self.predictor.object_history
            )
            
            # Save frame if it contains collisions
            if save_collision_frames and len(potential_collisions) > 0:
                self.visualizer.save_frame_with_collisions(
                    frame, tracked_objects, potential_collisions, frame_num
                )
            
            # Write to output video if specified
            if output_cap:
                output_cap.write(annotated_frame)
            
            # Display the frame with visualizations
            cv2.imshow("Collision Detection", annotated_frame)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.total_processing_time += processing_time
            self.frame_count += 1
            
            # Show progress
            if self.frame_count % 10 == 0:
                avg_time = self.total_processing_time / self.frame_count
                print(f"Processed {self.frame_count} frames, "
                      f"avg time: {avg_time:.3f}s, "
                      f"collisions found: {self.collision_count}")
            
            # Exit on key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Clean up
        if output_cap:
            output_cap.release()
        
        cv2.destroyAllWindows()
        
        # Create summary plot of collisions
        if self.all_collisions:
            self.visualizer.create_collision_summary_plot(
                self.all_collisions, 
                output_path="collision_analysis_summary.png"
            )
        
        # Prepare and return statistics
        stats = {
            'total_frames_processed': self.frame_count,
            'total_processing_time': self.total_processing_time,
            'average_processing_time_per_frame': self.total_processing_time / max(1, self.frame_count),
            'total_collisions_detected': self.collision_count,
            'unique_collisions': len(self.all_collisions),
            'video_path': video_path
        }
        
        return stats
    
    def print_statistics(self, stats: Dict):
        """
        Print processing statistics to console.
        
        Args:
            stats (Dict): Statistics from process_video method
        """
        print("\n" + "="*60)
        print("VIDEO COLLISION DETECTION - PROCESSING STATISTICS")
        print("="*60)
        print(f"Video file: {stats['video_path']}")
        print(f"Total frames processed: {stats['total_frames_processed']}")
        print(f"Total processing time: {stats['total_processing_time']:.2f} seconds")
        print(f"Average processing time per frame: {stats['average_processing_time_per_frame']:.3f} seconds")
        print(f"Total collision events detected: {stats['total_collisions_detected']}")
        print(f"Unique collisions across video: {stats['unique_collisions']}")
        print("="*60)


# Example usage
if __name__ == "__main__":
    # Initialize the collision detector
    detector = VideoCollisionDetector(
        confidence_threshold=0.5,
        safety_margin=40.0,
        time_horizon=2.0,
        min_velocity=2.0
    )
    
    # Set up video file path
    video_file = "When My City's Traffic Lights Turn Off __ ViralHog.mp4"
    
    # Check if video file exists
    if os.path.exists(video_file):
        print(f"Found video file: {video_file}")
        
        # Process the video
        start_time = time.time()
        stats = detector.process_video(
            video_path=video_file,
            frame_interval=5,  # Process every 5th frame for performance
            output_path="collision_detection_output.mp4",  # Save the output video
            save_collision_frames=True  # Save frames with collisions
        )
        end_time = time.time()
        
        # Print statistics
        detector.print_statistics(stats)
        
        print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")
        print("Processing complete!")
        print("Collision frames saved to 'collision_frames' directory")
        print("Collision analysis summary saved as 'collision_analysis_summary.png'")
    else:
        print(f"Error: Video file not found: {video_file}")
        print(f"Current working directory: {os.getcwd()}")
        print("Available files:")
        for file in os.listdir("."):
            print(f"  - {file}")