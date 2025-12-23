import os
import cv2
import numpy as np
from src.config import RAW_DATA_DIR, ROI_COORDS
from src.preprocessing import run_preprocessing_pipeline
from src.color_spaces import get_all_color_spaces

def main():
    print("Starting pipeline verification...")
    
    # Get a few sample images
    all_images = os.listdir(RAW_DATA_DIR)
    jpg_images = [f for f in all_images if f.endswith('.jpg')]
    sample_images = jpg_images[:5] # Test 5 images
    
    print(f"Testing on {len(sample_images)} images: {sample_images}")
    
    for img_name in sample_images:
        print(f"\nProcessing {img_name}...")
        img_path = os.path.join(RAW_DATA_DIR, img_name)
        
        # Run pipeline and save output
        # run_preprocessing_pipeline automatically calls visualize_preprocessing if save_output=True
        # and saves to src.config.PREPROCESSING_FIGURES_DIR
        processed = run_preprocessing_pipeline(
            img_path, 
            save_output=True, 
            output_filename=f"verify_{img_name}" 
        )
        
        if processed is None:
            print(f"FAILED: Could not process {img_name}")
            continue
            
        print(f"SUCCESS: Processed shape: {processed.shape}")
        
        # Verify flatten shapes
        color_spaces = get_all_color_spaces(processed)
        rgb_flat = color_spaces['rgb'].reshape(-1, 3)
        hsv_flat = color_spaces['hsv'].reshape(-1, 3)
        
        print(f"Flattened RGB shape: {rgb_flat.shape}")
        print(f"Flattened HSV shape: {hsv_flat.shape}")
        
        expected_pixels = ROI_COORDS[2] * ROI_COORDS[3] # W * H
        if rgb_flat.shape[0] != expected_pixels:
            print(f"WARNING: Expected {expected_pixels} pixels, got {rgb_flat.shape[0]}")
        else:
            print("Shape verification PASSED.")

    print("\nVerification complete. Check results/figures/preprocessing/ for details.")

if __name__ == "__main__":
    main()
