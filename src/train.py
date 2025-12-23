import os
import tensorflow as tf
import numpy as np
import datetime
from .config import (BATCH_SIZE, EPOCHS, LEARNING_RATE, IMAGE_SIZE, 
                     MODELS_DIR, LOGS_DIR, FIGURES_DIR, DEBUG_MODE)
from .data_loader import JaundiceDataGenerator, load_and_split_data
from .model import build_1dcnn_model, build_fusion_model
from .callbacks import get_callbacks
from .evaluate import evaluate_regression, save_metrics, evaluate_classification
from .visualization import plot_training_history, plot_confusion_matrix, plot_to_image
import matplotlib.pyplot as plt
import seaborn as sns

def train(mode='fusion', task='regression'):
    """
    Main training loop.
    Args:
        mode: 'fusion', 'rgb', or 'hsv'
        task: 'regression' or 'classification'
    """
    print(f"Starting training: Mode={mode}, Task={task}, Debug={DEBUG_MODE}")
    
    # 1. Load Data
    train_df, val_df, test_df = load_and_split_data(debug=DEBUG_MODE)
    
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # 2. Create Generators
    # Note: save_preprocessed=False during training to avoid IO bottleneck
    train_gen = JaundiceDataGenerator(
        train_df, 
        image_dir=os.path.join('data', 'images'), 
        batch_size=BATCH_SIZE, 
        mode=mode, 
        shuffle=True
    )
    
    val_gen = JaundiceDataGenerator(
        val_df, 
        image_dir=os.path.join('data', 'images'), 
        batch_size=BATCH_SIZE, 
        mode=mode, 
        shuffle=False
    )
    
    test_gen = JaundiceDataGenerator(
        test_df, 
        image_dir=os.path.join('data', 'images'), 
        batch_size=BATCH_SIZE, 
        mode=mode, 
        shuffle=False
    )
    
    # 3. Build Model
    # 3. Build Model
    # Determine input shape from generator (load one batch)
    try:
        X_sample, y_sample = train_gen[0]
    except Exception as e:
        print(f"Error loading batch from generator: {e}")
        return

    # Helper function to build model
    def create_model():
        num_classes = 3 if task == 'classification' else None
        
        if mode == 'fusion':
            input_shape = X_sample.shape[1:]
            print(f"Input Shape - Combined: {input_shape}")
            return build_fusion_model(input_shape, num_classes, LEARNING_RATE)
        else:
            input_shape = X_sample.shape[1:]
            print(f"Input Shape: {input_shape}")
            return build_1dcnn_model(input_shape, num_classes, LEARNING_RATE)

    # Detect GPUs and set strategy
    gpus = tf.config.list_physical_devices('GPU')
    if len(gpus) > 1:
        print(f"Running on {len(gpus)} GPUs with MirroredStrategy")
        strategy = tf.distribute.MirroredStrategy()
    else:
        print("Running on single device")
        strategy = tf.distribute.get_strategy() # Default strategy

    with strategy.scope():
        model = create_model()
        
    model.summary()
    
    # 4. Callbacks
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    model_name = f"model_{mode}_{task}_{timestamp}.keras"
    model_path = os.path.join(MODELS_DIR, model_name)
    log_dir = os.path.join(LOGS_DIR, f"{mode}_{task}_{timestamp}")
    
    callbacks = get_callbacks(model_path, log_dir)
    
    # 5. Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    # 6. Plot History
    plot_filename = f"history_{mode}_{task}_{timestamp}.png"
    plot_training_history(history, plot_filename)
    
    # 7. Evaluate on Test Set
    print("\nEvaluating on Test Set...")
    # Load best model
    best_model = tf.keras.models.load_model(model_path)
    
    # Predict
    # Generator returns batches, need to aggregate
    y_true = []
    y_pred = []
    
    for i in range(len(test_gen)):
        X_batch, y_batch = test_gen[i]
        preds = best_model.predict(X_batch, verbose=0)
        
        y_true.extend(y_batch)
        y_pred.extend(preds)
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if task == 'regression':
        metrics = evaluate_regression(y_true, y_pred)
    else:
        metrics = evaluate_classification(y_true, y_pred)
        # Plot Confusion Matrix
        cm_filename = f"cm_{mode}_{task}_{timestamp}.png"
        plot_confusion_matrix(metrics['Confusion Matrix'], cm_filename)
        
    print("\nTest Results:")
    print(metrics)
    
    save_metrics(metrics, f"metrics_{mode}_{task}_{timestamp}.csv")
    
    # 8. Log Evaluation to TensorBoard
    print("Logging evaluation metrics to TensorBoard...")
    test_log_dir = os.path.join(LOGS_DIR, f"{mode}_{task}_{timestamp}", 'test')
    test_summary_writer = tf.summary.create_file_writer(test_log_dir)
    
    with test_summary_writer.as_default():
        # Log Scalars
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                tf.summary.scalar(metric_name, value, step=EPOCHS)
        
        # Log Plots
        if task == 'classification':
             # Confusion Matrix
            cm = metrics['Confusion Matrix']
            figure = plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            
            cm_image = plot_to_image(figure)
            tf.summary.image("Confusion Matrix", cm_image, step=EPOCHS)
            
        elif task == 'regression':
             # True vs Pred Scatter Plot
            figure = plt.figure(figsize=(10, 8))
            plt.scatter(y_true, y_pred, alpha=0.5)
            plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--') # Ideal line
            plt.xlabel('True Values')
            plt.ylabel('Predictions')
            plt.title('True vs Predicted')
            plt.tight_layout()
            
            scatter_image = plot_to_image(figure)
            tf.summary.image("True vs Predicted", scatter_image, step=EPOCHS)
            
    print(f"Evaluation logs saved to {test_log_dir}")

    
    return history, metrics
