# AI-Based Vehicle Gate Pass Management System

A professional gate security web application using OpenCV, Haar Cascade, EasyOCR, SQLite, and Flask.

## Features

- Real-time camera feed with license plate detection
- EasyOCR-based plate text extraction
- Registered vehicle verification and access control
- Visitor manual entry and temporary pass recording
- Entry log storage with captured snapshots
- Modern dark-themed dashboard UI
- Performance-optimized detection pipeline with threaded camera capture

## Project Structure

- `app.py` - Flask backend routes and application logic
- `database/db_handler.py` - SQLite database helper for vehicles, logs, and visitors
- `detection/plate_detector.py` - Haar Cascade plate detection and frame processing
- `detection/ocr_reader.py` - EasyOCR text extraction and cleanup
- `templates/` - Web pages for dashboard, registration, manual entry, and logs
- `static/css/style.css` - Custom dashboard styles
- `static/js/dashboard.js` - Real-time status polling and denied access alert
- `captured_vehicles/` - Saved snapshots for each detection event
- `database/vehicles.db` - SQLite database file created automatically

## Requirements

Install using Python 3.9+:

```bash
pip install -r requirements.txt
```

> If you want a CPU-only PyTorch installation for EasyOCR, install `torch` using the official CPU wheel from https://pytorch.org/get-started/locally/

## Run the Application

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## How to Use

1. Open the dashboard and confirm the live camera feed is active.
2. Watch the latest detection card for `ACCESS GRANTED` or `ACCESS DENIED` updates.
3. Register known vehicles under **Vehicle Registration**.
4. Use **Visitor Pass** to add manual entries for unknown vehicles.
5. Review captured entries in **Entry Logs**.

## Adding Vehicles

- Navigate to **Vehicle Registration**.
- Enter vehicle number, owner name, type, and permission status (`allowed` or `denied`).
- Submit to add the record into the registered vehicle database.

## Manual Visitor Entry

- Navigate to **Visitor Pass**.
- Fill visitor name, phone, vehicle number, ID proof type, and visit purpose.
- This stores a temporary visitor pass without modifying the registered vehicle database.

## Camera Feed and Detection

- The dashboard shows the live MJPEG feed from the attached webcam.
- The system detects plates with Haar Cascade and crops the plate region for OCR.
- Recognized plates are validated against the SQLite database.
- A snapshot is saved for every detection event in `captured_vehicles/`.

## Notes

- Keep the camera aligned with the vehicle plate and use good lighting for best OCR results.
- The system is designed to run smoothly on normal laptops with optimized frame processing.
- Do not use YOLO; the detection uses lightweight Haar Cascade and EasyOCR.
