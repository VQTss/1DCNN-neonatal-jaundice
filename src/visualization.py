import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import cv2
import io
import tensorflow as tf
from .config import PREPROCESSING_FIGURES_DIR, TRAINING_FIGURES_DIR
from .utils import save_plot

def visualize_preprocessing(original, balanced, segmented, filename):
    """
    Visualize and save preprocessing steps.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # White Balanced
    axes[1].imshow(cv2.cvtColor(balanced, cv2.COLOR_BGR2RGB))
    axes[1].set_title('White Balanced')
    axes[1].axis('off')
    
    # Segmented
    if segmented is not None and segmented.size > 0:
        axes[2].imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
        axes[2].set_title(f'Skin Segmented {segmented.shape}')
    else:
        axes[2].text(0.5, 0.5, 'Segmentation Failed', ha='center')
    axes[2].axis('off')
    
    plt.tight_layout()
    save_plot(fig, os.path.join(PREPROCESSING_FIGURES_DIR, filename))

def plot_training_history(history, filename='training_history.png'):
    """
    Plot training loss and metrics.
    """
    metrics = [k for k in history.history.keys() if not k.startswith('val_')]
    
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 5 * len(metrics)))
    if len(metrics) == 1:
        axes = [axes]
        
    for i, metric in enumerate(metrics):
        ax = axes[i]
        ax.plot(history.history[metric], label=f'Train {metric}')
        if f'val_{metric}' in history.history:
            ax.plot(history.history[f'val_{metric}'], label=f'Val {metric}')
        ax.set_title(f'{metric.upper()}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(True)
        
    plt.tight_layout()
    save_plot(fig, os.path.join(TRAINING_FIGURES_DIR, filename))

def plot_confusion_matrix(cm, filename='confusion_matrix.png'):
    """
    Plot and save confusion matrix.
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    save_plot(plt.gcf(), os.path.join(METRICS_DIR, filename))

def plot_to_image(figure):
    """
    Converts the matplotlib plot specified by 'figure' to a PNG image and
    returns it. The supplied figure is closed and inaccessible after this call.
    """
    # Save the plot to a PNG in memory.
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    # Closing the figure prevents it from being displayed directly inside
    # the notebook.
    plt.close(figure)
    buf.seek(0)
    # Convert PNG buffer to TF image
    image = tf.image.decode_png(buf.getvalue(), channels=4)
    # Add the batch dimension
    image = tf.expand_dims(image, 0)
    return image
