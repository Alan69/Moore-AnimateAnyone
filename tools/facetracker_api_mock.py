"""
Mock face tracker API for testing without OpenSeeFace dependency
This provides a minimal implementation that returns dummy landmarks
"""

import numpy as np
import cv2


def face_image(frame, save_path=None):
    """
    Mock face image function that returns dummy landmarks
    
    Args:
        frame: Input image frame
        save_path: Optional save path (ignored in mock)
        
    Returns:
        tuple: (landmark_image, landmarks) where landmarks is a dummy array
    """
    height, width, c = frame.shape
    
    # Create a dummy landmark image (black frame)
    lmk_img = np.zeros_like(frame)
    
    # Create dummy landmarks (68 points for face)
    # This is a simplified version - in reality you'd need proper face detection
    dummy_landmarks = np.array([
        # Face outline (17 points)
        [width*0.1, height*0.3], [width*0.15, height*0.25], [width*0.2, height*0.2],
        [width*0.3, height*0.15], [width*0.4, height*0.1], [width*0.5, height*0.08],
        [width*0.6, height*0.1], [width*0.7, height*0.15], [width*0.8, height*0.2],
        [width*0.85, height*0.25], [width*0.9, height*0.3], [width*0.9, height*0.4],
        [width*0.9, height*0.5], [width*0.9, height*0.6], [width*0.9, height*0.7],
        [width*0.8, height*0.8], [width*0.7, height*0.85],
        
        # Right eyebrow (5 points)
        [width*0.2, height*0.25], [width*0.25, height*0.22], [width*0.3, height*0.2],
        [width*0.35, height*0.22], [width*0.4, height*0.25],
        
        # Left eyebrow (5 points)
        [width*0.6, height*0.25], [width*0.65, height*0.22], [width*0.7, height*0.2],
        [width*0.75, height*0.22], [width*0.8, height*0.25],
        
        # Nose (9 points)
        [width*0.5, height*0.3], [width*0.5, height*0.35], [width*0.5, height*0.4],
        [width*0.48, height*0.45], [width*0.5, height*0.5], [width*0.52, height*0.45],
        [width*0.45, height*0.55], [width*0.5, height*0.6], [width*0.55, height*0.55],
        
        # Right eye (6 points)
        [width*0.25, height*0.35], [width*0.3, height*0.33], [width*0.35, height*0.35],
        [width*0.35, height*0.38], [width*0.3, height*0.4], [width*0.25, height*0.38],
        
        # Left eye (6 points)
        [width*0.65, height*0.35], [width*0.7, height*0.33], [width*0.75, height*0.35],
        [width*0.75, height*0.38], [width*0.7, height*0.4], [width*0.65, height*0.38],
        
        # Outer mouth (12 points)
        [width*0.3, height*0.7], [width*0.35, height*0.68], [width*0.4, height*0.67],
        [width*0.45, height*0.68], [width*0.5, height*0.7], [width*0.55, height*0.68],
        [width*0.6, height*0.67], [width*0.65, height*0.68], [width*0.7, height*0.7],
        [width*0.65, height*0.72], [width*0.6, height*0.73], [width*0.55, height*0.72],
        
        # Inner mouth (8 points)
        [width*0.4, height*0.72], [width*0.45, height*0.71], [width*0.5, height*0.72],
        [width*0.55, height*0.71], [width*0.6, height*0.72], [width*0.55, height*0.74],
        [width*0.5, height*0.75], [width*0.45, height*0.74]
    ], dtype=np.float32)
    
    # Draw landmarks on the image
    for point in dummy_landmarks:
        cv2.circle(lmk_img, (int(point[0]), int(point[1])), 2, (0, 255, 0), -1)
    
    return lmk_img, dummy_landmarks


def get_model_base_path():
    """Mock function to return a dummy model path"""
    return "mock_model_path"
