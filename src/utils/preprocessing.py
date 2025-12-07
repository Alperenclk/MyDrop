from ultralytics import YOLO
import cv2
import numpy as np

class ClothingDetector:
    def __init__(self, model_path='yolo11n.pt'):
        """
        Initialize YOLO detector.
        Args:
            model_path (str): Path to the YOLO model weights. 
                              Defaults to 'yolo11n.pt' (YOLO11 Nano).
        """
        self.model = YOLO(model_path)
        # COCO classes: 0 is 'person'. We can focus on 'person' detection 
        # and then crop the person, assuming the clothing is on the person.
        # Or if we train a custom YOLO for clothing items, we would use that.
        # For Phase 1 base, we detect 'person' to crop out background.
        self.target_classes = [0] # person

    def detect_and_crop(self, image_path, save_crop=False, output_path=None):
        """
        Detect person/clothing and return the cropped image.
        Args:
            image_path (str): Path to input image.
            save_crop (bool): Whether to save the cropped image.
            output_path (str): Path to save the crop if save_crop is True.
        
        Returns:
            numpy.ndarray: Cropped image (RGB). Returns None if no detection.
            list: Bounding box [x1, y1, x2, y2].
        """
        # Run inference
        # Force CPU to avoid 'torchvision::nms' CUDA error on some setups
        results = self.model(image_path, verbose=False, device='cpu')
        
        # Process results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                if cls in self.target_classes:
                    # Get coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Load original image to crop
                    # Note: YOLO results.orig_img is BGR
                    orig_img = result.orig_img
                    
                    # Crop
                    crop = orig_img[y1:y2, x1:x2]
                    
                    # Convert to RGB for consistency with other modules
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    
                    if save_crop and output_path:
                        cv2.imwrite(output_path, crop) # Save as BGR (OpenCV default)
                        
                    return crop_rgb, [x1, y1, x2, y2]
        
        # If no detection found, return original image or None?
        # Let's return None to indicate failure to detect target
        return None, None

    def visualize(self, image_path):
        """
        Run inference and show results.
        """
        results = self.model(image_path)
        for r in results:
            im_array = r.plot()  # plot a BGR numpy array of predictions
            im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
            im.show() 
