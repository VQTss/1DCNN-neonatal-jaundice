import os
import sys
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Neonatal Jaundice 1DCNN Training')
    parser.add_argument('--mode', type=str, default='fusion', choices=['rgb', 'hsv', 'fusion'],
                        help='Input mode: rgb, hsv, or fusion')
    parser.add_argument('--task', type=str, default='regression', choices=['regression', 'classification'],
                        help='Task type: regression or classification')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--gpu', type=str, default='0', help='GPU ID(s) to use (e.g. 0 or 0,1)')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Set GPU Environment Variable BEFORE importing TensorFlow
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"Set CUDA_VISIBLE_DEVICES to: {args.gpu}")
    
    # 2. Import TensorFlow and enable Memory Growth
    import tensorflow as tf
    
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Enabled Memory Growth for {len(gpus)} GPUs")
        except RuntimeError as e:
            print(f"Memory Growth Error: {e}")
            
    # 3. Import Application Modules (now safe)
    from src.utils import seed_everything
    from src.train import train
    
    # Set Seed
    seed_everything(args.seed)
    
    print(f"Running with arguments: {args}")
    
    try:
        train(mode=args.mode, task=args.task)
    except Exception as e:
        print(f"An error occurred during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
