import unittest
import torch
import numpy as np
import os
import sys
from unittest.mock import MagicMock, patch

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.classifier import MultiTaskClassifier
from src.utils.preprocessing import ClothingDetector
from src.data.dataset import DeepFashionDataset

class TestSmartWardrobe(unittest.TestCase):
    
    def test_model_architecture(self):
        """Test if the model returns correct output shapes."""
        model = MultiTaskClassifier(num_categories=50, num_styles=10, num_colors=15)
        dummy_input = torch.randn(2, 3, 224, 224) # Batch size 2
        outputs = model(dummy_input)
        
        self.assertEqual(outputs['category'].shape, (2, 50))
        self.assertEqual(outputs['style'].shape, (2, 10))
        self.assertEqual(outputs['color'].shape, (2, 15))
        print("\nModel architecture test passed.")

    @patch('src.utils.preprocessing.YOLO')
    def test_clothing_detector(self, mock_yolo):
        """Test ClothingDetector with mocked YOLO."""
        # Setup mock return
        mock_result = MagicMock()
        mock_result.boxes = [MagicMock(cls=[0], xyxy=[[10, 10, 100, 100]])] # Person class
        mock_result.orig_img = np.zeros((200, 200, 3), dtype=np.uint8)
        
        mock_yolo_instance = mock_yolo.return_value
        mock_yolo_instance.return_value = [mock_result]
        
        detector = ClothingDetector()
        crop, bbox = detector.detect_and_crop("dummy_path.jpg")
        
        self.assertIsNotNone(crop)
        self.assertEqual(bbox, [10, 10, 100, 100])
        self.assertEqual(crop.shape, (90, 90, 3)) # 100-10 = 90
        print("\nClothing detector test passed.")

    def test_dataset_mock(self):
        """Test Dataset class logic (without actual files)."""
        # We can't easily test the full dataset without files, 
        # but we can check if it initializes and handles missing files gracefully as coded.
        dataset = DeepFashionDataset(root_dir="dummy_dir")
        self.assertEqual(len(dataset), 0)
        print("\nDataset graceful failure test passed.")

if __name__ == '__main__':
    unittest.main()
