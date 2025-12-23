import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.utils import Sequence
from sklearn.model_selection import train_test_split
from .config import (RAW_DATA_DIR, METADATA_FILE, 
                     TRAIN_SIZE, VAL_SIZE, TEST_SIZE, 
                     BATCH_SIZE, IMAGE_SIZE, ROI_COORDS, RANDOM_STATE)
from .preprocessing import run_preprocessing_pipeline, image_to_timeseries
from .color_spaces import get_all_color_spaces

class JaundiceDataGenerator(Sequence):
    def __init__(self, df, image_dir, batch_size=32, mode='fusion', 
                 shuffle=True, save_preprocessed=False):
        """
        Custom Data Generator for Jaundice 1DCNN.

        """
        super().__init__()
        self.df = df
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.mode = mode
        self.shuffle = shuffle
        self.save_preprocessed = save_preprocessed
        self.indices = np.arange(len(self.df))
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.df) / self.batch_size))

    def __getitem__(self, index):
        indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        batch_df = self.df.iloc[indices]
        
        X, y = self.__data_generation(batch_df)
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __data_generation(self, batch_df):
        X_rgb_list = []
        X_hsv_list = []
        y_list = []
        
        for i, row in batch_df.iterrows():
            img_name = row['image_idx']
            # Target: 'blood(mg/dL)' for regression
            label = row['blood(mg/dL)'] 
            
            img_path = os.path.join(self.image_dir, img_name)
            
            # Preprocessing Pipeline (WB + Segment)
            processed_img = run_preprocessing_pipeline(
                img_path, 
                save_output=self.save_preprocessed,
                output_filename=f"preproc_{img_name}" if self.save_preprocessed else None
            )
            
            if processed_img is None:
                continue
                
            # Resize to fixed size (128x128) as inferred from paper params
            processed_img = cv2.resize(processed_img, IMAGE_SIZE)
            
            # Color Space Conversion
            color_spaces = get_all_color_spaces(processed_img)
            
            # Flatten to 1D
            if self.mode == 'fusion':
                flat_rgb = image_to_timeseries(color_spaces['rgb'])
                flat_hsv = image_to_timeseries(color_spaces['hsv'])
                X_rgb_list.append(flat_rgb)
                X_hsv_list.append(flat_hsv)
                y_list.append(label)
                
            elif self.mode == 'rgb':
                flat_rgb = image_to_timeseries(color_spaces['rgb'])
                X_rgb_list.append(flat_rgb)
                y_list.append(label)

            elif self.mode == 'hsv':
                flat_hsv = image_to_timeseries(color_spaces['hsv'])
                X_hsv_list.append(flat_hsv)
                y_list.append(label)

        # Convert to numpy arrays
        y_batch = np.array(y_list, dtype=np.float32).reshape(-1, 1)
        
        if self.mode == 'fusion':
            # Concatenate RGB and HSV along channel/time axis (axis 1)
            # RGB: (Batch, 3, 16384), HSV: (Batch, 3, 16384) -> Combined: (Batch, 6, 16384)
            X_rgb = np.array(X_rgb_list)
            X_hsv = np.array(X_hsv_list)
            X_batch = np.concatenate([X_rgb, X_hsv], axis=1)
            return X_batch, y_batch
        elif self.mode == 'rgb':
            return np.array(X_rgb_list), y_batch
        elif self.mode == 'hsv':
            return np.array(X_hsv_list), y_batch
            
        return np.array(X_rgb_list), y_batch

def load_and_split_data(csv_path=METADATA_FILE, debug=False):
    """
    Load CSV and split into Train/Val/Test.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    if debug:
        df = df.head(50) # Small subset
        
    # Split: Train vs (Val+Test)
    # config: TEST=0.1, VAL=0.1 -> Train=0.8
    test_val_size = TEST_SIZE + VAL_SIZE
    
    train_df, temp_df = train_test_split(
        df, test_size=test_val_size, random_state=RANDOM_STATE
    )
    
    # Split: Val vs Test
    # relative size of test in temp_df
    relative_test_size = TEST_SIZE / test_val_size 
    
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test_size, random_state=RANDOM_STATE
    )
    
    return train_df, val_df, test_df
