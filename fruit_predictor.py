import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image
import matplotlib.pyplot as plt

class FruitClassifier:
    def __init__(self, model_path='fruit_classifier_model.h5', class_indices_path='class_indices.json'):
        """
        Initialize the fruit classifier with trained model and class indices.
        """
        self.model_path = model_path
        self.class_indices_path = class_indices_path
        self.model = None
        self.class_names = None
        self.img_width = 150
        self.img_height = 150
        
        self.load_model()
        self.load_class_indices()
    
    def load_model(self):
        """Load the trained model."""
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}...")
            self.model = tf.keras.models.load_model(self.model_path)
            print("Model loaded successfully!")
        else:
            raise FileNotFoundError(f"Model file '{self.model_path}' not found. Please train the model first.")
    
    def load_class_indices(self):
        """Load class indices mapping."""
        if os.path.exists(self.class_indices_path):
            with open(self.class_indices_path, 'r') as f:
                class_indices = json.load(f)
            # Reverse the mapping to get index -> class name
            self.class_names = {v: k for k, v in class_indices.items()}
            print(f"Loaded class names: {list(class_indices.keys())}")
        else:
            print(f"Warning: Class indices file '{self.class_indices_path}' not found.")
            print("Using default class names: ['Apples', 'Bananas', 'Oranges']")
            self.class_names = {0: 'Apples', 1: 'Bananas', 2: 'Oranges'}
    
    def preprocess_image(self, image_path):
        """
        Preprocess the image for prediction.
        """
        try:
            # Load and resize image
            img = Image.open(image_path)
            img = img.convert('RGB')  # Ensure RGB format
            img = img.resize((self.img_width, self.img_height))
            
            # Convert to numpy array and normalize
            img_array = np.array(img)
            img_array = img_array.astype('float32') / 255.0
            img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
            
            return img_array
        except Exception as e:
            raise Exception(f"Error preprocessing image: {str(e)}")
    
    def predict(self, image_path):
        """
        Predict the fruit class for a given image.
        """
        if self.model is None:
            raise Exception("Model not loaded. Please check if the model file exists.")
        
        # Preprocess image
        img_array = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        predicted_class_index = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        # Get class name
        predicted_class = self.class_names.get(predicted_class_index, f"Class_{predicted_class_index}")
        
        return {
            'class': predicted_class,
            'confidence': float(confidence),
            'all_predictions': {self.class_names.get(i, f"Class_{i}"): float(prob) 
                              for i, prob in enumerate(predictions[0])}
        }
    
    def predict_and_display(self, image_path):
        """
        Predict and display results with the image.
        """
        result = self.predict(image_path)
        
        # Display image
        img = Image.open(image_path)
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Input Image: {os.path.basename(image_path)}")
        
        # Display prediction results
        plt.subplot(1, 2, 2)
        classes = list(result['all_predictions'].keys())
        probabilities = list(result['all_predictions'].values())
        
        bars = plt.barh(classes, probabilities)
        plt.xlabel('Confidence')
        plt.title('Prediction Results')
        plt.xlim(0, 1)
        
        # Color the highest bar differently
        max_idx = probabilities.index(max(probabilities))
        bars[max_idx].set_color('orange')
        
        # Add percentage labels
        for i, (cls, prob) in enumerate(zip(classes, probabilities)):
            plt.text(prob + 0.01, i, f'{prob:.1%}', va='center')
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n🎯 Prediction: {result['class']}")
        print(f"🔥 Confidence: {result['confidence']:.1%}")
        print("\n📊 All Predictions:")
        for cls, prob in result['all_predictions'].items():
            print(f"  {cls}: {prob:.1%}")


def test_classifier():
    """
    Test the classifier with sample images from your dataset.
    """
    try:
        classifier = FruitClassifier()
        
        # Test with images from your dataset
        test_images = []
        fruits_dir = 'fruits_dataset'
        
        # Get a few test images from each category
        for fruit_folder in ['Apples', 'Bananas', 'Oranges']:
            folder_path = os.path.join(fruits_dir, fruit_folder)
            if os.path.exists(folder_path):
                images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                if images:
                    # Take first image as test
                    test_images.append(os.path.join(folder_path, images[0]))
        
        if not test_images:
            print("No test images found. Please check your dataset structure.")
            return
        
        print(f"Testing with {len(test_images)} sample images...")
        
        for i, image_path in enumerate(test_images):
            print(f"\n{'='*50}")
            print(f"Testing Image {i+1}: {image_path}")
            print('='*50)
            
            try:
                classifier.predict_and_display(image_path)
            except Exception as e:
                print(f"Error predicting image {image_path}: {str(e)}")
                
    except Exception as e:
        print(f"Error initializing classifier: {str(e)}")


def predict_single_image(image_path):
    """
    Predict a single image without displaying plots.
    """
    try:
        classifier = FruitClassifier()
        result = classifier.predict(image_path)
        
        print(f"\n🍎 Image: {os.path.basename(image_path)}")
        print(f"🎯 Predicted Fruit: {result['class']}")
        print(f"🔥 Confidence: {result['confidence']:.1%}")
        
        return result
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return None


if __name__ == '__main__':
    print("🍎🍌🍊 Fruit Classifier Prediction Tool 🍊🍌🍎")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists('fruit_classifier_model.h5'):
        print("❌ Trained model not found!")
        print("Please run the training script first to create 'fruit_classifier_model.h5'")
    else:
        print("✅ Model found! Ready for predictions.")
        
        # Test with your dataset images
        test_classifier()
        
        # Example of predicting a single image
        # predict_single_image('fruits_dataset/Apples/apple_001.jpg')  # Replace with actual image path 