import os
import tqdm
from src.config import PREPROCESSING_FIGURES_DIR, DEBUG_MODE
from src.data_loader import load_and_split_data, JaundiceDataGenerator

def save_all_preprocessed_images():
    print(f"Starting batch preprocessing...")
    print(f"Output directory: {PREPROCESSING_FIGURES_DIR}")
    
    # 1. Load all data (merge train/val/test or just load raw CSV if simpler, 
    # but using load_and_split_data ensures we see exactly what the model sees)
    train_df, val_df, test_df = load_and_split_data(debug=False) # Process ALL data, ignore debug flag for count
    
    # Combine all DataFrames
    import pandas as pd
    all_df = pd.concat([train_df, val_df, test_df])
    print(f"Total images to process: {len(all_df)}")
    
    # 2. Initialize Generator with save_preprocessed=True
    # We use batch_size=1 to process one by one easily
    gen = JaundiceDataGenerator(
        all_df, 
        image_dir=os.path.join('data', 'images'), 
        batch_size=1, 
        mode='rgb', # Mode doesn't matter for preprocessing saving
        shuffle=False,
        save_preprocessed=True
    )
    
    # 3. Iterate to trigger processing and saving
    # The generator calls run_preprocessing_pipeline which handles saving if save_preprocessed=True
    for i in tqdm.tqdm(range(len(gen)), desc="Processing Images"):
        try:
            # Just accessing the item triggers __data_generation
            _ = gen[i] 
        except Exception as e:
            print(f"Error processing batch {i}: {e}")

    print("\nProcessing complete!")
    print(f"Images saved to: {PREPROCESSING_FIGURES_DIR}")

if __name__ == "__main__":
    # Create directory if not exists (should be handled by config/utils but good to be safe)
    os.makedirs(PREPROCESSING_FIGURES_DIR, exist_ok=True)
    save_all_preprocessed_images()
