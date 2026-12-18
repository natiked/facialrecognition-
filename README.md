# Face Recognition Attendance System

A simple Python script that loads reference student/person images from a folder, encodes their faces with `face_recognition`, matches live webcam feeds using OpenCV, and logs recognized names to `attendance.txt`.

## Features

- **Folder-Based Dataset:** Loads images from a user-specified directory and uses each filename (without extension) as the person's name.
- **Face Encoding:** Computes face encodings for reference images and appends encoding logs to `EncodeList.txt`.
- **Configurable Launch Delay:** Waits a user-specified number of seconds before starting the recognition loop.
- **Live Webcam Overlay:** Downscales frames for faster processing, draws bounding boxes and labels on matched faces, and exits on `q`.
- **Attendance Logging:** Writes the launch timestamp and recognized names to `attendance.txt`.

## Requirements

- **Python:** 3.x
- **Webcam** (default device index `0`)
- **Pre-existing files in working directory:** `EncodeList.txt` and `attendance.txt` (opened with `'r+'`, which requires the files to exist beforehand)

### Python Packages

```bash
pip install opencv-python face-recognition numpy
