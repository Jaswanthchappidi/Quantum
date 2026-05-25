import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from qnn_model import create_qcnn_model
import os
import argparse
from preprocess import BrainTumorPreprocessor
import time

class BrainTumorPredictor:
    """
    Brain Tumor Detection Inference Engine
    """
    
    def __init__(self, model_path, model_type='simple', device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type
        self.class_names = ['No Tumor', 'Tumor Detected']
        
        # Initialize model
        self.model = create_qcnn_model(model_type)
        self.load_model(model_path)
        
        # Initialize preprocessor
        self.preprocessor = BrainTumorPreprocessor()
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Predictor initialized with {model_type} model on {self.device}")
    
    def load_model(self, model_path):
        """Load trained model weights"""
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_image(self, image_path, apply_preprocessing=True):
        """Preprocess input image"""
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Apply preprocessing pipeline
        if apply_preprocessing:
            processed_image = self.preprocessor.preprocess_image(image)
        else:
            processed_image = image.resize((128, 128), Image.LANCZOS)
        
        # Apply transforms
        tensor_image = self.transform(processed_image).unsqueeze(0)
        
        return tensor_image, processed_image
    
    def predict_single(self, image_path, apply_preprocessing=True, return_probs=True):
        """Predict on a single image"""
        start_time = time.time()
        
        # Preprocess image
        tensor_image, processed_image = self.preprocess_image(image_path, apply_preprocessing)
        tensor_image = tensor_image.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(tensor_image)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Extract results
        prediction = self.class_names[predicted.item()]
        confidence_score = confidence.item()
        probs = probabilities.cpu().numpy()[0] if return_probs else None
        
        inference_time = time.time() - start_time
        
        return {
            'prediction': prediction,
            'confidence': confidence_score,
            'probabilities': dict(zip(self.class_names, probs)) if probs is not None else None,
            'inference_time': inference_time,
            'processed_image': processed_image
        }
    
    def predict_batch(self, image_paths, apply_preprocessing=True):
        """Predict on a batch of images"""
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_single(image_path, apply_preprocessing)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'prediction': 'Error',
                    'confidence': 0.0,
                    'error': str(e)
                })
        
        return results
    
    def visualize_prediction(self, image_path, save_path=None, apply_preprocessing=True):
        """Visualize prediction with image and results"""
        # Get prediction
        result = self.predict_single(image_path, apply_preprocessing)
        
        # Load original image
        original_image = Image.open(image_path).convert('RGB')
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Processed image
        axes[1].imshow(result['processed_image'])
        axes[1].set_title('Preprocessed Image')
        axes[1].axis('off')
        
        # Prediction results
        if result['probabilities']:
            classes = list(result['probabilities'].keys())
            probs = list(result['probabilities'].values())
            
            bars = axes[2].bar(classes, probs, color=['green' if p == max(probs) else 'blue' for p in probs])
            axes[2].set_title(f'Prediction: {result["prediction"]}\nConfidence: {result["confidence"]:.3f}')
            axes[2].set_ylabel('Probability')
            axes[2].set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, prob in zip(bars, probs):
                axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{prob:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return result
    
    def generate_attention_map(self, image_path, layer_name='conv3'):
        """Generate attention/activation map"""
        tensor_image, _ = self.preprocess_image(image_path)
        tensor_image = tensor_image.to(self.device)
        
        # Hook to capture intermediate activations
        activations = {}
        
        def hook_fn(module, input, output):
            activations[layer_name] = output
        
        # Register hook
        if hasattr(self.model, layer_name):
            handle = getattr(self.model, layer_name).register_forward_hook(hook_fn)
        else:
            print(f"Layer {layer_name} not found in model")
            return None
        
        # Forward pass
        with torch.no_grad():
            _ = self.model(tensor_image)
        
        # Remove hook
        handle.remove()
        
        # Process activations
        if layer_name in activations:
            activation = activations[layer_name][0]  # First sample in batch
            activation = torch.mean(activation, dim=0).cpu().numpy()  # Average across channels
            
            # Normalize activation map
            activation = (activation - activation.min()) / (activation.max() - activation.min())
            
            return activation
        
        return None
    
    def visualize_attention(self, image_path, save_path=None):
        """Visualize attention map overlay"""
        # Get attention map
        attention_map = self.generate_attention_map(image_path)
        
        if attention_map is None:
            print("Could not generate attention map")
            return
        
        # Load and resize original image
        original_image = Image.open(image_path).convert('RGB')
        original_image = original_image.resize((128, 128), Image.LANCZOS)
        original_array = np.array(original_image) / 255.0
        
        # Resize attention map to match image
        attention_resized = cv2.resize(attention_map, (128, 128))
        
        # Create heatmap
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention map
        im1 = axes[1].imshow(attention_resized, cmap='jet')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1])
        
        # Overlay
        overlay = original_array * 0.7 + plt.cm.jet(attention_resized)[:, :, :3] * 0.3
        axes[2].imshow(overlay)
        axes[2].set_title('Attention Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def batch_inference(model_path, image_dir, output_file, model_type='simple'):
    """Run batch inference on a directory of images"""
    predictor = BrainTumorPredictor(model_path, model_type)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_paths = []
    
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_paths.append(os.path.join(root, file))
    
    print(f"Found {len(image_paths)} images")
    
    # Run predictions
    results = predictor.predict_batch(image_paths)
    
    # Save results
    with open(output_file, 'w') as f:
        f.write("Image Path,Prediction,Confidence,No Tumor Prob,Tumor Prob,Inference Time\n")
        for result in results:
            if 'error' not in result:
                probs = result['probabilities']
                f.write(f"{result['image_path']},{result['prediction']},{result['confidence']:.4f},"
                       f"{probs['No Tumor']:.4f},{probs['Tumor Detected']:.4f},"
                       f"{result['inference_time']:.4f}\n")
            else:
                f.write(f"{result['image_path']},Error,0.0,0.0,0.0,0.0\n")
    
    print(f"Results saved to {output_file}")
    
    # Print summary
    successful_predictions = [r for r in results if 'error' not in r]
    if successful_predictions:
        tumor_count = sum(1 for r in successful_predictions if 'Tumor' in r['prediction'])
        no_tumor_count = len(successful_predictions) - tumor_count
        avg_confidence = np.mean([r['confidence'] for r in successful_predictions])
        avg_time = np.mean([r['inference_time'] for r in successful_predictions])
        
        print(f"\nSummary:")
        print(f"Successful predictions: {len(successful_predictions)}")
        print(f"Tumor detected: {tumor_count}")
        print(f"No tumor: {no_tumor_count}")
        print(f"Average confidence: {avg_confidence:.3f}")
        print(f"Average inference time: {avg_time:.3f}s")

def main():
    parser = argparse.ArgumentParser(description='Brain Tumor Detection Inference')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--image_path', type=str,
                       help='Path to single image for prediction')
    parser.add_argument('--image_dir', type=str,
                       help='Directory containing images for batch prediction')
    parser.add_argument('--output_file', type=str, default='predictions.csv',
                       help='Output file for batch predictions')
    parser.add_argument('--model_type', type=str, default='simple',
                       choices=['simple', 'hybrid'], help='Model type')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization')
    parser.add_argument('--attention', action='store_true',
                       help='Generate attention map')
    parser.add_argument('--no_preprocess', action='store_true',
                       help='Skip preprocessing pipeline')
    
    args = parser.parse_args()
    
    # Single image prediction
    if args.image_path:
        predictor = BrainTumorPredictor(args.model_path, args.model_type)
        
        if args.visualize:
            result = predictor.visualize_prediction(
                args.image_path, 
                save_path='prediction_visualization.png',
                apply_preprocessing=not args.no_preprocess
            )
        else:
            result = predictor.predict_single(
                args.image_path,
                apply_preprocessing=not args.no_preprocess
            )
        
        print(f"\nPrediction Results:")
        print(f"Image: {args.image_path}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Inference Time: {result['inference_time']:.4f}s")
        
        if result['probabilities']:
            print("\nClass Probabilities:")
            for class_name, prob in result['probabilities'].items():
                print(f"  {class_name}: {prob:.4f}")
        
        if args.attention:
            predictor.visualize_attention(args.image_path, 'attention_map.png')
    
    # Batch prediction
    elif args.image_dir:
        batch_inference(args.model_path, args.image_dir, args.output_file, args.model_type)
    
    else:
        print("Please provide either --image_path for single prediction or --image_dir for batch prediction")

if __name__ == '__main__':
    main()