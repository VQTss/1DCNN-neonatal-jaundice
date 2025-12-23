from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input, Concatenate
from tensorflow.keras.optimizers import Adam

import tensorflow as tf
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.losses import MeanSquaredError, SparseCategoricalCrossentropy

def build_1dcnn_model(input_shape, num_classes=None, learning_rate=0.01):
    """
    Build 1DCNN model for bilirubin prediction (based on paper).
    
    Args:
        input_shape: tuple (timesteps, features) e.g., (N, 3)
        num_classes: None for regression, int for classification
    
    Returns:
        Compiled Keras model
    """
    model = Sequential([
        # Block 1
        Conv1D(32, kernel_size=3, activation='relu', padding='same', 
               input_shape=input_shape),
        MaxPooling1D(pool_size=2, padding='same'),
        
        # Block 2
        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2, padding='same'),
        
        # Block 3
        Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2, padding='same'),
        
        # Block 4
        Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2, padding='same'),
        
        # Flatten
        Flatten(),
        
        # Dense layers
        Dense(256, activation='relu'),
        Dropout(0.3),
        
        Dense(128, activation='relu'),
        Dropout(0.5),
        
        # Output layer
        Dense(1, activation='linear') if num_classes is None 
        else Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    if num_classes is None:
        # Regression
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae'] # Standard string usually works, but let's try object if fails
        )
    else:
        # Classification
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    return model

def build_fusion_model(input_shape, num_classes=None, learning_rate=0.01):
    """
    Build fusion model combining RGB and HSV features (based on paper).
    Accepts single concatenated input (Timesteps=6, Features=16384).
    Internal Lambda layers split it back to RGB (3, ...) and HSV (3, ...).
    """
    
    # Single Input (6, 16384)
    combined_input = Input(shape=input_shape, name='combined_input')
    
    # Split using Lambda layers
    # RGB is first 3 channels/timesteps
    rgb_branch = tf.keras.layers.Lambda(lambda x: x[:, :3, :], name='rgb_split')(combined_input)
    # HSV is last 3 channels/timesteps
    hsv_branch = tf.keras.layers.Lambda(lambda x: x[:, 3:, :], name='hsv_split')(combined_input)
    
    # ========== RGB Branch ==========
    x_rgb = Conv1D(32, 3, activation='relu', padding='same')(rgb_branch)
    x_rgb = MaxPooling1D(2, padding='same')(x_rgb)
    
    x_rgb = Conv1D(64, 3, activation='relu', padding='same')(x_rgb)
    x_rgb = MaxPooling1D(2, padding='same')(x_rgb)
    
    x_rgb = Conv1D(128, 3, activation='relu', padding='same')(x_rgb)
    x_rgb = MaxPooling1D(2, padding='same')(x_rgb)
    
    x_rgb = Conv1D(128, 3, activation='relu', padding='same')(x_rgb)
    x_rgb = MaxPooling1D(2, padding='same')(x_rgb)
    
    x_rgb = Flatten()(x_rgb)
    
    # ========== HSV Branch ==========
    x_hsv = Conv1D(32, 3, activation='relu', padding='same')(hsv_branch)
    x_hsv = MaxPooling1D(2, padding='same')(x_hsv)
    
    x_hsv = Conv1D(64, 3, activation='relu', padding='same')(x_hsv)
    x_hsv = MaxPooling1D(2, padding='same')(x_hsv)
    
    x_hsv = Conv1D(128, 3, activation='relu', padding='same')(x_hsv)
    x_hsv = MaxPooling1D(2, padding='same')(x_hsv)
    
    x_hsv = Conv1D(128, 3, activation='relu', padding='same')(x_hsv)
    x_hsv = MaxPooling1D(2, padding='same')(x_hsv)
    
    x_hsv = Flatten()(x_hsv)
    
    # ========== Concatenate ==========
    concatenated = Concatenate()([x_rgb, x_hsv])
    
    # ========== Dense Layers ==========
    x = Dense(256, activation='relu')(concatenated)
    x = Dropout(0.3)(x)
    
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    # ========== Output =x=========
    if num_classes is None:
        output = Dense(1, activation='linear', name='output')(x)
        loss = 'mse'
        metrics = ['mae']
    else:
        output = Dense(num_classes, activation='softmax', name='output')(x)
        loss = 'sparse_categorical_crossentropy'
        metrics = ['accuracy']
    
    # Build model
    model = Model(inputs=combined_input, outputs=output)
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics
    )
    
    return model
