"""
Optimized version of the video collision detection algorithm with performance improvements.
"""
import cv2
import numpy as np
import os
from typing import List, Dict
import time
from collections import defaultdict
import threading
from queue import Queue

from frame_extractor import FrameExtractor
from object_detector import ObjectDetector
from object_tracker import SortTracker
from collision_predictor import CollisionPredictor
from collision_visualizer import CollisionVisualizer


class OptimizedVideoCollisionDetector:
    """
    Optimized version of the video collision detector with performance improvements.
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.5,
                 safety_margin: float = 40.0,
                 time_horizon: float = 2.0,
                 min_velocity: float = 2.0,
                 use_multiprocessing: bool = False):
        """
        Initialize the OptimizedVideoCollisionDetector.
        
        Args:
            confidence_threshold (float): Minimum confidence for object detection
            safety_margin (float): Minimum safe distance between objects (pixels)
            time_horizon (float): Time horizon for collision prediction (seconds)
            min_velocity (float): Minimum velocity to consider for collision prediction
            use_multiprocessing (bool): Whether to use multiprocessing for detection
        """
        self.detector = ObjectDetector(confidence_threshold=confidence_threshold)
        self.tracker = SortTracker(max_age=10, min_hits=3, iou_threshold=0.3)
        self.predictor = CollisionPredictor(
            safety_margin=safety_margin,
            time_horizon=time_horizon,
            min_velocity=min_velocity
        )
        self.visualizer = CollisionVisualizer()
        
        # Optimization flags
        self.use_multiprocessing = use_multiprocessing
        
        # Stats for performance monitoring
        self.frame_count = 0
        self.total_processing_time = 0.0
        self.collision_count = 0
        self.all_collisions = []
        
        # For adaptive frame skipping
        self.processing_times = []
        self.adaptive_frame_skip = 1
        self.target_fps = 5  # Target processing rate
        
        # Object history for trajectory smoothing
        self.object_trajectories = defaultdict(list)
        self.max_trajectory_length = 5
    
    def smooth_position(self, obj_id: str, new_pos: tuple, alpha: float = 0.3) -> tuple:
        """
        Apply exponential smoothing to object positions for more stable trajectories.
        
        Args:
            obj_id (str): Object identifier
            new_pos (tuple): New position (x, y)
            alpha (float): Smoothing factor (0-1, lower = more smoothing)
            
        Returns:
            tuple: Smoothed position (x, y)
        """
        if obj_id in self.object_trajectories and len(self.object_trajectories[obj_id]) > 0:
            prev_pos = self.object_trajectories[obj_id][-1]
            smoothed_x = alpha * new_pos[0] + (1 - alpha) * prev_pos[0]
            smoothed_y = alpha * new_pos[1] + (1 - alpha) * prev_pos[1]
            smoothed_pos = (smoothed_x, smoothed_y)
        else:
            smoothed_pos = new_pos
        
        # Update trajectory history
        self.object_trajectories[obj_id].append(smoothed_pos)
        if len(self.object_trajectories[obj_id]) > self.max_trajectory_length:
            self.object_trajectories[obj_id] = self.object_trajectories[obj_id][-self.max_trajectory_length:]
        
        return smoothed_pos
    
    def adaptive_frame_skipping(self, current_processing_time: float) -> int:
        """
        Adjust frame skipping based on processing performance.
        
        Args:
            current_processing_time (float): Time to process the current frame
            
        Returns:
            int: Number of frames to skip
        """
        self.processing_times.append(current_processing_time)
        
        # Keep only last 10 measurements for adaptive calculation
        if len(self.processing_times) > 10:
            self.processing_times = self.processing_times[-10:]
        
        # Calculate average processing time
        avg_processing_time = sum(self.processing_times) / len(self.processing_times)
        
        # Adjust frame skip to achieve target FPS
        # If we're processing faster than needed, we can increase frame rate (decrease skip)
        # If we're processing slower than needed, we should decrease frame rate (increase skip)
        if avg_processing_time > 0:
            target_frame_time = 1.0 / self.target_fps
            ratio = target_frame_time / avg_processing_time
            self.adaptive_frame_skip = max(1, int(1.0 / max(ratio, 0.1)))
        
        return self.adaptive_frame_skip
    
    def process_video(self, 
                     video_path: str, 
                     initial_frame_interval: int = 5, 
                     output_path: str = None,
                     save_collision_frames: bool = True,
                     max_frames: int = None) -> Dict:
        """
        Process a video file to detect potential collisions with optimizations.
        
        Args:
            video_path (str): Path to the input video file
            initial_frame_interval (int): Initial frame processing interval
            output_path (str): Path to save the output video (optional)
            save_collision_frames (bool): Whether to save frames with collisions
            max_frames (int): Maximum number of frames to process (None for all)
            
        Returns:
            Dict: Processing statistics
        """
        print(f"Starting OPTIMIZED video collision detection on: {video_path}")
        print(f"Initial frame interval: {initial_frame_interval}")
        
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
            output_cap = cv2.VideoWriter(output_path, fourcc, fps//initial_frame_interval, (width, height))
        
        # Initialize frame extractor
        extractor = FrameExtractor(video_path)
        
        # Process each frame
        frame_num = 0
        actual_frame_interval = initial_frame_interval
        
        for frame_num, frame in extractor.extract_frames(interval=actual_frame_interval):
            start_time = time.time()
            
            # Detect objects in the frame
            detections = self.detector.detect_objects(frame)
            
            # Update tracking with new detections
            tracked_objects = self.tracker.update_tracks(detections)
            
            # Apply position smoothing to tracked objects
            for obj in tracked_objects:
                obj_id = f"obj_{obj['id']}"
                obj['center'] = self.smooth_position(obj_id, obj['center'])
                # Update bbox center too
                center_x, center_y = obj['center']
                w = obj['bbox'][2] - obj['bbox'][0]
                h = obj['bbox'][3] - obj['bbox'][1]
                obj['bbox'] = [
                    int(center_x - w/2), int(center_y - h/2),
                    int(center_x + w/2), int(center_y + h/2)
                ]
            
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
            cv2.imshow("Optimized Collision Detection", annotated_frame)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.total_processing_time += processing_time
            self.frame_count += 1
            
            # Adaptive frame skipping
            if self.frame_count % 5 == 0:  # Adjust every 5 frames
                actual_frame_interval = self.adaptive_frame_skipping(processing_time)
            
            # Show progress
            if self.frame_count % 10 == 0:
                avg_time = self.total_processing_time / self.frame_count
                print(f"Processed {self.frame_count} frames, "
                      f"interval: {actual_frame_interval}, "
                      f"avg time: {avg_time:.3f}s, "
                      f"collisions found: {self.collision_count}")
            
            # Check max frames limit
            if max_frames and self.frame_count >= max_frames:
                print(f"Reached max frames limit: {max_frames}")
                break
            
            # Exit on key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User interrupted processing")
                break
        
        # Clean up
        if output_cap:
            output_cap.release()
        
        cv2.destroyAllWindows()
        
        # Create summary plot of collisions
        if self.all_collisions:
            self.visualizer.create_collision_summary_plot(
                self.all_collisions, 
                output_path="optimized_collision_analysis_summary.png"
            )
        
        # Prepare and return statistics
        stats = {
            'total_frames_processed': self.frame_count,
            'total_processing_time': self.total_processing_time,
            'average_processing_time_per_frame': self.total_processing_time / max(1, self.frame_count),
            'total_collisions_detected': self.collision_count,
            'unique_collisions': len(self.all_collisions),
            'video_path': video_path,
            'final_frame_interval': actual_frame_interval,
            'target_processing_fps': self.target_fps
        }
        
        return stats
    
    def print_statistics(self, stats: Dict):
        """
        Print processing statistics to console.
        
        Args:
            stats (Dict): Statistics from process_video method
        """
        print("\n" + "="*70)
        print("OPTIMIZED VIDEO COLLISION DETECTION - PROCESSING STATISTICS")
        print("="*70)
        print(f"Video file: {stats['video_path']}")
        print(f"Total frames processed: {stats['total_frames_processed']}")
        print(f"Total processing time: {stats['total_processing_time']:.2f} seconds")
        print(f"Average processing time per frame: {stats['average_processing_time_per_frame']:.3f} seconds")
        print(f"Target processing FPS: {stats['target_processing_fps']}")
        print(f"Final frame interval used: {stats['final_frame_interval']}")
        print(f"Total collision events detected: {stats['total_collisions_detected']}")
        print(f"Unique collisions across video: {stats['unique_collisions']}")
        print("="*70)


# Example usage
if __name__ == "__main__":
    # Initialize the optimized collision detector
    detector = OptimizedVideoCollisionDetector(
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
        
        # Process the video with optimizations
        start_time = time.time()
        stats = detector.process_video(
            video_path=video_file,
            initial_frame_interval=5,  # Process every 5th frame initially
            output_path="optimized_collision_detection_output.mp4",  # Save the output video
            save_collision_frames=True,  # Save frames with collisions
            max_frames=100  # Limit to 100 frames for this test
        )
        end_time = time.time()
        
        # Print statistics
        detector.print_statistics(stats)
        
        print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")
        print("Optimized processing complete!")
        print("Collision frames saved to 'collision_frames' directory")
        print("Collision analysis summary saved as 'optimized_collision_analysis_summary.png'")
    else:
        print(f"Error: Video file not found: {video_file}")
        print(f"Current working directory: {os.getcwd()}")
        print("Available files:")
        for file in os.listdir("."):
            print(f"  - {file}")