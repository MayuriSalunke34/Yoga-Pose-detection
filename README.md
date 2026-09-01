# 🧘 Yoga Pose Detection using Deep Learning

Detects a person's yoga pose from an image or a live webcam feed. Body landmarks
are extracted using **MediaPipe Pose Landmarker** (a deep-learning pose estimation
model), and a set of joint-angle rules classifies the pose (Tree Pose, Warrior II,
Downward Dog, T Pose, etc.), helping users check whether their posture is correct.

## ✨ Features
- Detects 33 body landmarks using a deep-learning pose estimation model
- Classifies common yoga poses using joint angles (shoulders, elbows, hips, knees)
- Works on a static image **or** live webcam
- Draws the detected skeleton + pose name on the output
- Easy to extend with new poses

## 🛠️ Tech Stack
`Python` `OpenCV` `MediaPipe` `NumPy` `Deep Learning` `Computer Vision`

## 📂 Project Structure
```
2-yoga-pose-detection/
├── detect_image.py        # Run pose detection on a single image
├── detect_webcam.py        # Run pose detection live on webcam
├── pose_classifier.py      # Angle-based pose classification logic
├── utils.py                 # Angle calculation helper
├── requirements.txt
└── pose_landmarker.task     # (you download this — see below)
```

## ⚙️ Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the pose landmarker model** (one-time, ~5–30 MB depending on variant)
   ```bash
   curl -o pose_landmarker.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
   ```
   Place the downloaded `pose_landmarker.task` file in this project folder
   (same folder as `detect_image.py`).

   > For higher accuracy (slower), you can instead use `pose_landmarker_full` or
   > `pose_landmarker_heavy` from the same MediaPipe model zoo.

## ▶️ How to Run

**On an image:**
```bash
python detect_image.py --image path/to/photo.jpg
```
This saves `output_result.jpg` with the detected skeleton and predicted pose name.

**On live webcam:**
```bash
python detect_webcam.py
```
Press `q` to quit.

## 🧠 How It Works
1. MediaPipe's Pose Landmarker (a pre-trained deep-learning model, BlazePose)
   detects 33 keypoints on the body (shoulders, elbows, wrists, hips, knees, ankles...).
2. `utils.calculate_angle()` computes the angle at each joint using basic trigonometry.
3. `pose_classifier.classify_pose()` compares these angles against known ranges for
   each pose and returns the best match (or "Unknown / Adjust Posture" if none fit).

## 📈 Future Improvements
- Add more yoga poses (Cobra, Chair, Triangle, etc.)
- Train a proper ML/DL classifier (e.g., a small neural network) on the angle
  features instead of hard-coded rules, using a labeled yoga-pose dataset
- Give real-time correction feedback ("straighten your left knee")

## 👩‍💻 Author
**Mayuri Salunke**
