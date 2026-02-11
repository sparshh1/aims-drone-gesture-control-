# aims-drone-gesture-control-
I made a drone gesture control system that has a sequence playback important for demonstration and supervised autopilot have to add more feature but enjoy.

AI powered AIMS project drone that enables intuitive drone control using natural hand gestures.

Features

- Real time gesture recognition: 21 point hand landmark tracking 
- Gesture recording nd playback: Teach your drone choreography and replay sequences
- multi hand Support: Track both hands simultaneously for complex commands
- Voice feedback: Audio confirmation of detected gestures
- Adjustable Confidence: Customizable threshold for gesture detection
- Live Camera Feed: Visual overlay showing hand skeleton and detected commands

Supported Gestures
| Victory Sign | Front Flip | Acrobatic maneuver |
| Open Palm | Hover | Stabilize in place |
| Closed Fist | Land | Emergency landing |
| point Up | Ascend | Increase altitude |
| point Down | Descend | Decrease altitude |
| Point Left | Yaw Left | Rotate left |
| Point Right | Yaw Right | Rotate right |

## Installation


Setup

1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/gesture-drone-controller.git
cd gesture-drone-controller
```

2. Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies

```bash
pip install numpy==1.26.4
pip install protobuf==3.20.3
pip install tensorflow-macos==2.15.0
pip install tensorflow-metal==1.1.0
pip install mediapipe==0.10.9
pip install opencv-python streamlit pyttsx3 djitellopy
```

For other systems:
```bash
pip install -r requirements.txt
```

4. Grant camera permissions
   - macOS: System Settings → Privacy & Security → Camera → Enable for Terminal

## 🚀 Quick Start

### 1️⃣ Collect Training Data

```bash
python collect_data.py
```

- Creates folders for each gesture in `my_dataset/images/`
- Press 'c' to capture images (capture 50-100 per gesture)
- Press 'n' to move to next gesture

### 2️⃣ Train the Model

```bash
python "TRAIN MODEL.py"
```

- Extracts hand landmarks from images
- Trains neural network (50 epochs)
- Saves `drone_model.h5` and `classes.npy`

### 3️⃣ Run the Controller

```bash
streamlit run app.py
```

- Opens browser at `http://localhost:8501`
- Shows live camera feed with gesture detection
- Use sidebar controls for recording/playback

## Usage Guide

### Recording Gesture Sequences

1. Click  REC in sidebar
2. Perform gestures in order 
3. Click STOP to save
4. Sequence saved as `sequence_YYYYMMDD_HHMMSS.json`

### Playing Back Sequences

1. Click ▶️ PLAY to execute saved sequence
2. Adjust "Playback Speed" slider for timing
3. Watch orange "PLAYBACK" indicator on video

### Managing Sequences

- Load: Select from "💾 Saved Sequences" dropdown
- Delete: Remove unwanted sequences
- Clear: Reset current sequence

##  How It Works

### Pipeline Architecture

```
Camera Feed → MediaPipe Hand Tracking → Feature Extraction (126D vector) 
→ Neural Network → Gesture Classification → Drone Command → UDP/WiFi → Drone
```

### Model Architecture

```python
Input (126,)  # 21 landmarks × 3 coords (x,y,z) × 2 hands
    ↓
Dense(256, relu) + BatchNorm + Dropout(0.2)
    ↓
Dense(128, elu) + Dropout(0.2)
    ↓
Dense(64, selu)
    ↓
Dense(num_classes, softmax)  # Output probabilities
```

### Confidence Threshold

- Model outputs probability distribution over gestures
- Only executes if confidence > 85% (adjustable)
- "Dead" class for no-gesture state

## 📊 Project Structure

```
gesture-drone-controller/
├── app.py                      # Main Streamlit interface
├── TRAIN MODEL.py              # Model training script
├── collect_data.py             # Data collection tool
├── drone_model.h5              # Trained model (generated)
├── classes.npy                 # Gesture labels (generated)
├── hand_landmarker.task        # MediaPipe model (auto-downloaded)
├── my_dataset/
│   └── images/
│       ├── gesture up/
│       ├── gesture down/
│       └── ...
├── sequence_*.json             # Saved gesture sequences
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```


## 🔧 Configuration

### Adjust Confidence Threshold
```python
if confidence > 0.85:  
```

### Modify Gesture Hold Time
```python
gesture_buffer = []  
if len(gesture_buffer) >= 5 and all(g == gesture_name for g in gesture_buffer):
```

## 🐛 Troubleshooting

### Camera Not Found
- Check camera permissions in System Settings
- Verify camera works: `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"`

### MediaPipe Import Error
- Uninstall and reinstall with correct Protobuf version
- `pip install protobuf==3.20.3 mediapipe==0.10.9 --force-reinstall`

### Low Accuracy
- Collect more training data (100+ images per gesture)
- Ensure consistent lighting and hand positioning
- Lower confidence threshold temporarily

### Playback Not Working
- Ensure sequence was recorded (check sidebar status)
- Verify "🎥 Camera Active" checkbox is enabled
- Increase playback speed slider

## 📚 Research & References

- [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands.html) - Google's hand tracking solution
- [DJI Tello SDK](https://dl-cdn.ryzerobotics.com/downloads/Tello/Tello%20SDK%202.0%20User%20Guide.pdf) - Drone communication protocol
- [TensorFlow Keras](https://www.tensorflow.org/guide/keras) - Deep learning framework

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

##  License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Author

Your Name
- GitHub: [@sparshh1](https://github.com/sparshh1)
- LinkedIn: [Sparsh Tyagi](https://www.linkedin.com/in/sparsh-tyagi-0a3776215/)

## Acknowledgments

- Google MediaPipe team for hand tracking technology
- DJI for Tello drone platform
- Streamlit for rapid prototyping framework

## 📧 Contact

Questions? Reach out at sparshtyagi207@gmail.com or open an issue!

---

⭐ Star this repo if you found it helpful!
