import cv2
import numpy as np
import os
from .config import ROI_COORDS, ROI_COORDS
from .visualization import visualize_preprocessing

def get_target_yellow_lab():
    """
    Calculate the target LAB values for standard yellow (BGR: 0, 255, 255).
    """
    yellow_bgr = np.uint8([[[0, 255, 255]]])
    yellow_lab = cv2.cvtColor(yellow_bgr, cv2.COLOR_BGR2LAB)
    return yellow_lab[0, 0]

def white_balance(image, save_output=False, filename=None):
    """
    Apply white balancing using a yellow reference card.
    """
    # 1. Convert BGR to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 2. Define yellow color range (OpenCV HSV range: H: 0-179, S: 0-255, V: 0-255)
    # Adjusting range based on typical yellow card appearance
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    
    # 3. Create mask for yellow regions
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # 4. Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    balanced_image = image.copy()
    
    if contours:
        # Get largest contour (the card)
        yellow_card_contour = max(contours, key=cv2.contourArea)
        
        # Create a mask for the card to compute mean stats
        card_mask = np.zeros_like(mask)
        cv2.drawContours(card_mask, [yellow_card_contour], -1, 255, -1)
        
        # 5. Get LAB values of yellow card
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        mean_card_lab = cv2.mean(lab_image, mask=card_mask)[:3] # L, A, B
        
        # Target LAB for yellow
        target_lab = get_target_yellow_lab()
        
        # 6. Calculate scaling factors
        # Avoid division by zero
        scale_l = target_lab[0] / (mean_card_lab[0] + 1e-5)
        scale_a = target_lab[1] / (mean_card_lab[1] + 1e-5)
        scale_b = target_lab[2] / (mean_card_lab[2] + 1e-5)
        
        # 7. Apply correction
        lab_planes = list(cv2.split(lab_image))
        # Clip to valid range 0-255
        lab_planes[0] = np.clip(lab_planes[0] * scale_l, 0, 255).astype(np.uint8)
        lab_planes[1] = np.clip(lab_planes[1] * scale_a, 0, 255).astype(np.uint8)
        lab_planes[2] = np.clip(lab_planes[2] * scale_b, 0, 255).astype(np.uint8)
        
        balanced_lab = cv2.merge(lab_planes)
        balanced_image = cv2.cvtColor(balanced_lab, cv2.COLOR_LAB2BGR)
    
    return balanced_image

def segment_skin(image, roi_coords=None):
    """
    Segment skin using fixed ROI.
    """
    if roi_coords is None:
        roi_coords = ROI_COORDS
        
    x, y, w, h = roi_coords
    
    # Ensure ROI is within image bounds
    img_h, img_w = image.shape[:2]
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    
    skin_region = image[y:y+h, x:x+w]
    return skin_region

def image_to_timeseries(image):
    """
    Flatten spatial dimensions (H, W, C) -> (C, H*W)
    Paper treats Channels as Time Steps (3) and Pixels as Features.
    """
    h, w, c = image.shape
    # Transpose to (C, H, W) then flatten spatial
    image_transposed = np.transpose(image, (2, 0, 1))
    return image_transposed.reshape(c, -1)

def run_preprocessing_pipeline(image_path, save_output=False, output_filename=None):
    """
    Run the full pipeline on a single image.
    """
    if not os.path.exists(image_path):
        return None
        
    # Read Image
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # White Balance
    balanced = white_balance(image)
    
    # Segment Skin
    segmented = segment_skin(balanced)
    
    # Visualize/Save
    if save_output and output_filename:
        visualize_preprocessing(image, balanced, segmented, output_filename)
        
    # Validation: Check if segmented is valid
    if segmented.size == 0:
        return None
        
    # Convert to Time Series (Flatten)
    return segmented
