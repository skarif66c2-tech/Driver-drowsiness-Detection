# Driver Drowsiness Detection

A Python desktop application that monitors a driver in real time and detects signs of drowsiness using computer vision and facial landmark analysis.

## Features

- Real-time webcam monitoring
- Eye closure detection using Eye Aspect Ratio (EAR)
- Yawn detection using mouth aspect ratio
- Visual dashboard with live status
- Cross-platform audible alert system
- Lightweight desktop UI built with Tkinter

## Tech Stack

- Python
- OpenCV
- dlib
- NumPy
- SciPy
- imutils
- Tkinter

## Project Structure

```text
DriverDrowsiness/
├─ DrowsinessDetector.py   # Main application
├─ SVMclassifier.dat       # Facial landmark predictor model
├─ requirements.txt        # Python dependencies
├─ run.bat                 # Windows launcher
├─ run.py                  # Cross-platform launcher
├─ README.md               # Project documentation
├─ LICENSE                 # MIT license
├─ .gitignore              # Git ignore rules
├─ SCREENSHOTS.docx        # Optional demo screenshots/documentation
└─ .github/                # Optional GitHub metadata (if added later)
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd DriverDrowsiness
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

Windows:

```bash
run.bat
```

Or:

```bash
python run.py
```

### 5. Use the app

- Start monitoring from the Tkinter UI
- Look at the camera feed
- Press `q` in the camera window to stop monitoring

## Notes

- This project uses a webcam connected to the local machine.
- dlib requires compatible system dependencies and may require a valid Python environment for your OS.
- The main detection thresholds are defined in the script and may need adjustment depending on camera quality and lighting conditions.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Disclaimer

This project is intended for educational and experimentation purposes and is not a substitute for professional driver safety systems.
