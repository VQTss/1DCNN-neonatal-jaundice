import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def seed_everything(seed=42):
    """
    Set seeds for reproducibility.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def save_plot(fig, filename):
    """
    Save a matplotlib figure to the specified filename.
    """
    fig.savefig(filename, bbox_inches='tight')
    plt.close(fig)
