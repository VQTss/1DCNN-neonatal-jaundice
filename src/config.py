import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'images')  # Images are directly in data/images
METADATA_FILE = os.path.join(DATA_DIR, 'chd_jaundice_published_2.csv')

MODELS_DIR = os.path.join(BASE_DIR, 'models', 'saved_models')
LOGS_DIR = os.path.join(BASE_DIR, 'logs', 'fit')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
PREPROCESSING_FIGURES_DIR = os.path.join(FIGURES_DIR, 'preprocessing')
TRAINING_FIGURES_DIR = os.path.join(FIGURES_DIR, 'training')
METRICS_DIR = os.path.join(RESULTS_DIR, 'metrics')

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(PREPROCESSING_FIGURES_DIR, exist_ok=True)
os.makedirs(TRAINING_FIGURES_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

# Data Split
TEST_SIZE = 0.1
VAL_SIZE = 0.1
TRAIN_SIZE = 0.8
RANDOM_STATE = 42

# Image Processing
IMAGE_SIZE = (128, 128)
# ROI Coords: (x, y, w, h) - Based on plan (approximate forehead)
ROI_COORDS = (100, 100, 367, 367) 

# Training Hyperparameters
BATCH_SIZE = 2
EPOCHS = 150
LEARNING_RATE = 0.001

# Debugging
DEBUG_MODE = False
DEBUG_SAMPLE_SIZE = 50  # Number of samples to use in debug mode
