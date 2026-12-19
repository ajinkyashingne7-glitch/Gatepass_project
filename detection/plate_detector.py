"""
Indian Number Plate Detection Module
=====================================
A standalone, reusable module for detecting and recognizing Indian license plates
using Haar Cascade Classifier and Pytesseract OCR.

Author: Number Plate Detection Project
License: MIT

Usage Example:
    from plate_detector import PlateDetector
    
    detector = PlateDetector()
    plates = detector.detect_plates_in_image('image.jpg')
    for plate in plates:
        print(f"Detected: {plate['text']}, Confidence: {plate['confidence']}")
"""

import os
import re
import cv2
import pytesseract
import threading
import time
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Callable
from pathlib import Path

try:
    import winsound
except Exception:
    winsound = None


class PlateDetector:
    """
    Intelligent Indian Number Plate Detection System
    
    Features:
    - Cascade classifier-based plate detection
    - OCR-based plate text recognition
    - Automatic text cleaning and validation
    - Frame-by-frame video processing
    - Batch image processing
    """
    
    def __init__(self,
                 cascade_path: str = "haarcascade_indian_plate_number.xml",
                 capture_dir: Optional[str] = None,
                 event_callback: Optional[Callable] = None,
                 match_callback: Optional[Callable] = None,
                 tesseract_path: str = r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                 roi_scale_x: float = 2.0,
                 roi_scale_y: float = 2.0,
                 blur_kernel: Tuple[int, int] = (5, 5),
                 min_plate_size: Tuple[int, int] = (60, 20)):
        """
        Initialize the plate detector.
        
        Args:
            cascade_path (str): Path to Haar Cascade XML file
            tesseract_path (str): Path to Tesseract-OCR executable
            roi_scale_x (float): X-axis scaling factor for ROI preprocessing
            roi_scale_y (float): Y-axis scaling factor for ROI preprocessing
            blur_kernel (tuple): Kernel size for Gaussian blur
            min_plate_size (tuple): Minimum plate size (width, height)
        """
        self.cascade_path = self._resolve_cascade_path(cascade_path)
        self.plate_cascade = cv2.CascadeClassifier(self.cascade_path)
        
        # Set Tesseract path
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # Detection parameters
        self.roi_scale_x = roi_scale_x
        self.roi_scale_y = roi_scale_y
        self.blur_kernel = blur_kernel
        self.min_plate_size = min_plate_size
        self.scale_factor = 1.1
        self.min_neighbors = 4
        # Live detection / app integration fields
        self.capture_dir = capture_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "captured_vehicles")
        os.makedirs(self.capture_dir, exist_ok=True)
        self.event_callback = event_callback
        self.match_callback = match_callback
        self.running = False
        self._thread = None
        self.latest_frame = None
        self.latest_frame_bytes = None
        self.latest_status = {}
        self.target_plate = None
        
        if self.plate_cascade.empty():
            raise ValueError(f"Failed to load cascade classifier from {self.cascade_path}")

    # ----------------------- Live detector control -----------------------
    def start(self) -> None:
        """Start background camera capture and detection thread."""
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background detection."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _open_camera(self):
        """Open camera with a safer backend fallback on Windows."""
        backends = [
            getattr(cv2, 'CAP_DSHOW', None),
            getattr(cv2, 'CAP_MSMF', None),
            getattr(cv2, 'CAP_ANY', None),
        ]
        for backend in backends:
            if backend is None:
                continue
            try:
                cap = cv2.VideoCapture(0, backend)
                if cap.isOpened():
                    # try to set a common format to avoid MSMF grab failures
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    return cap
                cap.release()
            except Exception:
                continue
        return None

    def _run(self) -> None:
        """Background camera loop: capture frames, detect plates, and invoke callbacks."""
        cap = self._open_camera()
        if cap is None or not cap.isOpened():
            self.latest_status = {"error": "camera_unavailable"}
            return

        lost_frames = 0
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    lost_frames += 1
                    if lost_frames >= 8:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        time.sleep(0.2)
                        cap = self._open_camera()
                        lost_frames = 0
                    time.sleep(0.05)
                    continue
                lost_frames = 0

                plates = self._detect_plates_in_frame(frame)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

                if plates:
                    for plate in plates:
                        plate_text = plate.get('text')
                        confidence = plate.get('confidence', 0)
                        x, y, w, h = plate.get('coordinates', (0, 0, 0, 0))

                        # Try to enrich detection with registered vehicle info
                        try:
                            match_info = self.match_callback(plate_text) if self.match_callback and plate_text else None
                        except Exception:
                            match_info = None

                        if match_info:
                            permission_status = match_info.get('permission_status', '').lower()
                            status_text = 'GRANTED' if permission_status == 'allowed' else 'DENIED'
                            owner_name = match_info.get('owner_name', 'Unknown')
                            vehicle_type = match_info.get('vehicle_type', 'Unknown')
                            message = (
                                'Access granted for registered vehicle.' if status_text == 'GRANTED' else 'Vehicle found but permission is denied.'
                            )
                        else:
                            status_text = 'DENIED'
                            owner_name = 'Unknown'
                            vehicle_type = 'Unknown'
                            message = 'Unknown vehicle detected. Use manual visitor pass to record temporary access.'

                        # Draw overlay on frame to show plate, owner and access status
                        try:
                            color = (0, 255, 0) if status_text == 'GRANTED' else (0, 0, 255)
                            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                            # Plate text
                            cv2.putText(frame, f"{plate_text}", (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            # Owner name
                            cv2.putText(frame, f"Owner: {owner_name}", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                            # Access status
                            cv2.putText(frame, f"Status: {status_text}", (x, y + h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        except Exception:
                            pass

                        # Play a short beep to indicate detection (Windows only)
                        try:
                            if winsound:
                                winsound.Beep(1500 if status_text == 'GRANTED' else 800, 200)
                            else:
                                print('\a', end='')
                        except Exception:
                            pass

                        # Save snapshot
                        snapshot_filename = f"plate_{plate_text}_{timestamp}.jpg" if plate_text else f"plate_{timestamp}.jpg"
                        snapshot_path = os.path.join(self.capture_dir, snapshot_filename)
                        try:
                            cv2.imwrite(snapshot_path, frame)
                        except Exception:
                            snapshot_path = None

                        # Update latest status with enriched information
                        self.latest_status = {
                            "vehicle_number": plate_text or "",
                            "status": status_text,
                            "owner_name": owner_name,
                            "vehicle_type": vehicle_type,
                            "confidence": confidence,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "image_path": snapshot_path,
                            "target_plate": self.target_plate,
                            "message": message,
                        }

                        # Call event callback (app will decide what to do)
                        try:
                            if self.event_callback:
                                self.event_callback(plate_text, confidence, os.path.basename(snapshot_path) if snapshot_path else None)
                        except Exception:
                            pass

                # Re-encode frame (with overlays) for streaming endpoints
                try:
                    _, jpeg = cv2.imencode('.jpg', frame)
                    self.latest_frame_bytes = jpeg.tobytes()
                except Exception:
                    self.latest_frame_bytes = None

                time.sleep(0.02)
        finally:
            cap.release()

    def get_frame(self) -> Optional[bytes]:
        """Return last encoded JPEG frame bytes for streaming endpoints."""
        return self.latest_frame_bytes

    def set_target_plate(self, plate: Optional[str]) -> None:
        """Set a specific target plate to monitor."""
        self.target_plate = plate
    
    def _resolve_cascade_path(self, cascade_path: str) -> str:
        """Resolve cascade classifier path with fallbacks."""
        # Check current directory
        if os.path.exists(cascade_path):
            return cascade_path
        
        # Check common OpenCV data path
        fallback = os.path.join(cv2.data.haarcascades, cascade_path)
        if os.path.exists(fallback):
            return fallback
        
        # Raise error if not found
        raise FileNotFoundError(
            f"Cascade file '{cascade_path}' not found in current directory "
            f"or OpenCV data path ({cv2.data.haarcascades})"
        )
    
    def clean_plate_text(self, text: str) -> str:
        """
        Clean OCR output to extract valid plate characters.
        
        Args:
            text (str): Raw OCR text
            
        Returns:
            str: Cleaned text (uppercase alphanumeric only)
        """
        return re.sub(r'[^A-Z0-9]', '', text.upper())

    def preprocess_roi(self, roi: cv2.Mat) -> cv2.Mat:
        """
        Preprocess region of interest for better OCR.
        
        Applies:
        - Upscaling for better resolution
        - Gaussian blur for noise reduction
        - Binary threshold with Otsu's method
        
        Args:
            roi (cv2.Mat): Region of interest image
            
        Returns:
            cv2.Mat: Preprocessed binary image
        """
        # Upscale ROI
        roi = cv2.resize(roi, None, fx=self.roi_scale_x, fy=self.roi_scale_y)
        
        # Apply Gaussian blur
        roi = cv2.GaussianBlur(roi, self.blur_kernel, 0)
        
        # Apply binary threshold with Otsu's method
        _, thresh = cv2.threshold(
            roi, 0, 255, 
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        return thresh
    
    def extract_plate_text(self, roi: cv2.Mat) -> Optional[str]:
        """
        Extract text from plate region using OCR.
        
        Args:
            roi (cv2.Mat): Preprocessed region of interest
            
        Returns:
            Optional[str]: Extracted and cleaned plate text, or None if extraction fails
        """
        try:
            text = pytesseract.image_to_string(
                roi,
                config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )
            cleaned = self.clean_plate_text(text)
            return cleaned if cleaned else None
        except Exception as e:
            print(f"OCR Error: {e}")
            return None
    
    def detect_plates_in_image(self, image_path: str) -> List[Dict]:
        """
        Detect plates in a single image.
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            List[Dict]: List of detected plates with details
                Each dict contains:
                - 'text': Plate number text
                - 'coordinates': (x, y, w, h) bounding box
                - 'confidence': Confidence score (0-100)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        return self._detect_plates_in_frame(frame)
    
    def detect_plates_batch(self, image_dir: str) -> Dict[str, List[Dict]]:
        """
        Batch detect plates in all images in a directory.
        
        Args:
            image_dir (str): Path to directory containing images
            
        Returns:
            Dict[str, List[Dict]]: Results keyed by filename
        """
        results = {}
        
        for filename in os.listdir(image_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                filepath = os.path.join(image_dir, filename)
                try:
                    results[filename] = self.detect_plates_in_image(filepath)
                except Exception as e:
                    results[filename] = {'error': str(e)}
        
        return results
    
    def _detect_plates_in_frame(self, frame: cv2.Mat) -> List[Dict]:
        """
        Internal method to detect plates in a frame.
        
        Args:
            frame (cv2.Mat): Input frame/image
            
        Returns:
            List[Dict]: List of detected plates
        """
        detected_plates = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect plates using cascade classifier
        plates = self.plate_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_plate_size
        )
        
        # Process each detected plate
        for (x, y, w, h) in plates:
            roi = gray[y:y+h, x:x+w]
            
            if roi.size == 0:
                continue
            
            # Preprocess ROI
            thresh = self.preprocess_roi(roi)
            
            # Extract text
            plate_text = self.extract_plate_text(thresh)
            
            if plate_text:
                confidence = 85  # Default confidence (can be enhanced with ML)
                detected_plates.append({
                    'text': plate_text,
                    'coordinates': (x, y, w, h),
                    'confidence': confidence
                })
        
        return detected_plates
    
    def detect_from_camera(self, target_plate: Optional[str] = None, 
                          timeout: int = 0) -> Dict:
        """
        Detect plates from camera feed.
        
        Args:
            target_plate (str, optional): Specific plate to search for
            timeout (int): Timeout in seconds (0 = infinite)
            
        Returns:
            Dict: Detection results
        """
        cap = cv2.VideoCapture(0)
        detections = []
        frame_count = 0
        
        if not cap.isOpened():
            return {'error': 'Camera not accessible'}
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                plates = self._detect_plates_in_frame(frame)
                
                if plates:
                    for plate in plates:
                        if target_plate is None or plate['text'] == target_plate:
                            detections.append({
                                'frame': frame_count,
                                'plate': plate['text'],
                                'coordinates': plate['coordinates']
                            })
                
                frame_count += 1
                
                # Optional: Break on timeout
                if timeout > 0 and frame_count > timeout * 30:  # Assuming 30 FPS
                    break
        
        finally:
            cap.release()
        
        return {
            'frames_processed': frame_count,
            'detections': detections,
            'unique_plates': list(set([d['plate'] for d in detections]))
        }
    
    def draw_detections(self, image_path: str, output_path: str) -> None:
        """
        Draw detection boxes on image and save.
        
        Args:
            image_path (str): Input image path
            output_path (str): Output image path
        """
        frame = cv2.imread(image_path)
        plates = self.detect_plates_in_image(image_path)
        
        for plate in plates:
            x, y, w, h = plate['coordinates']
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            # Put text
            cv2.putText(frame, plate['text'], (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imwrite(output_path, frame)
        print(f"Annotated image saved to: {output_path}")
    
    def validate_plate_format(self, plate_text: str) -> bool:
        """
        Validate if text matches Indian plate format.
        
        Typical format: XX00XX0000 (2 letters, 2 digits, 2 letters, 4 digits)
        
        Args:
            plate_text (str): Plate text to validate
            
        Returns:
            bool: True if valid format
        """
        # Indian plate format (flexible matching)
        pattern = r'^[A-Z]{2}\d{2}[A-Z]{2}\d{4}$'
        return bool(re.match(pattern, plate_text))


# ============================================================================
# Utility Functions (For quick usage without class instantiation)
# ============================================================================

def quick_detect(image_path: str, cascade_path: str = "haarcascade_indian_plate_number.xml") -> List[str]:
    """
    Quick plate detection function.
    
    Args:
        image_path (str): Path to image
        cascade_path (str): Path to cascade classifier
        
    Returns:
        List[str]: List of detected plate texts
    """
    detector = PlateDetector(cascade_path=cascade_path)
    plates = detector.detect_plates_in_image(image_path)
    return [p['text'] for p in plates]


def quick_validate(plate_text: str) -> bool:
    """Quick validation of plate format."""
    detector = PlateDetector()
    return detector.validate_plate_format(plate_text)


if __name__ == "__main__":
    # Example usage
    print("Indian Number Plate Detection Module")
    print("=" * 50)
    
    # Example 1: Detect plates in an image
    try:
        detector = PlateDetector()
        print("\n✅ Detector initialized successfully")
        
        # Uncomment to test with an image
        # plates = detector.detect_plates_in_image('test_image.jpg')
        # for plate in plates:
        #     print(f"Plate: {plate['text']}, Confidence: {plate['confidence']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
