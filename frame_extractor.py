import cv2
import os
from typing import Generator, Tuple


class FrameExtractor:
    """
    Extracts frames from a video file at specified intervals.
    """
    
    def __init__(self, video_path: str):
        """
        Initialize the FrameExtractor with a video path.
        
        Args:
            video_path (str): Path to the video file
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
    
    def get_video_info(self) -> Tuple[int, int, float]:
        """
        Get video information: frame count, fps, and duration.
        
        Returns:
            Tuple[int, int, float]: (frame_count, fps, duration_in_seconds)
        """
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        duration = frame_count / fps
        
        return frame_count, fps, duration
    
    def extract_frames(self, interval: int = 1) -> Generator[Tuple[int, any], None, None]:
        """
        Extract frames from the video at specified intervals.
        
        Args:
            interval (int): Extract every Nth frame (default: 1 - every frame)
            
        Yields:
            Tuple[int, any]: (frame_number, frame_image)
        """
        frame_number = 0
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break
                
            if frame_number % interval == 0:
                yield frame_number, frame
                
            frame_number += 1
    
    def extract_specific_frame(self, frame_number: int) -> any:
        """
        Extract a specific frame from the video.
        
        Args:
            frame_number (int): The frame number to extract
            
        Returns:
            any: The frame image or None if frame doesn't exist
        """
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        
        if current_frame != frame_number:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            
        ret, frame = self.cap.read()
        
        if ret:
            return frame
        else:
            return None
    
    def save_frames(self, output_dir: str, interval: int = 1, prefix: str = "frame"):
        """
        Save extracted frames to a directory.
        
        Args:
            output_dir (str): Directory to save frames
            interval (int): Save every Nth frame
            prefix (str): Prefix for saved frame files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        for frame_number, frame in self.extract_frames(interval):
            filename = os.path.join(output_dir, f"{prefix}_{frame_number:06d}.jpg")
            cv2.imwrite(filename, frame)
    
    def __del__(self):
        """Release the video capture object."""
        if hasattr(self, 'cap'):
            self.cap.release()


# Example usage
if __name__ == "__main__":
    # Extract frames from the video
    video_file = "When My City's Traffic Lights Turn Off __ ViralHog.mp4"
    
    if os.path.exists(video_file):
        extractor = FrameExtractor(video_file)
        frame_count, fps, duration = extractor.get_video_info()
        
        print(f"Video Info: {frame_count} frames, {fps:.2f} FPS, {duration:.2f} seconds")
        
        # Extract every 10th frame for faster processing
        print("Extracting frames...")
        count = 0
        for frame_num, frame in extractor.extract_frames(interval=10):
            print(f"Processing frame {frame_num}")
            count += 1
            # You can add processing logic here
            if count >= 10:  # Just process first 10 frames as example
                break
        
        print("Frame extraction completed.")
    else:
        print(f"Video file not found: {video_file}")