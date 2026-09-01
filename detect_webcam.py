"""
Yoga Pose Detection - Live Webcam Mode
------------------------------------------
Uses your webcam to detect body landmarks in real time (MediaPipe Pose
Landmarker) and classifies the yoga pose being performed, showing it live
on screen.

Before running, download the pose landmarker model (one-time step) and
save it in this folder as 'pose_landmarker.task' — see README.md.

Usage:
    python detect_webcam.py

Press 'q' to quit.
"""
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_classifier import classify_pose

MODEL_PATH = "pose_landmarker.task"

latest_result = {"pose_landmarks": None}


def result_callback(result, output_image, timestamp_ms):
    latest_result["pose_landmarks"] = result.pose_landmarks


def build_detector():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_poses=1,
        result_callback=result_callback,
    )
    return vision.PoseLandmarker.create_from_options(options)


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)


def main():
    try:
        detector = build_detector()
    except Exception as e:
        print(f"Could not load model at '{MODEL_PATH}'. Did you download it? See README.md.\n{e}")
        return

    cap = cv2.VideoCapture(0)
    start_time = time.time()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Could not access webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int((time.time() - start_time) * 1000)
        detector.detect_async(mp_image, timestamp_ms)

        pose_name = "No Person Detected"
        landmarks_list = latest_result["pose_landmarks"]

        if landmarks_list:
            landmarks = landmarks_list[0]
            pose_name, _ = classify_pose(landmarks, vision.PoseLandmark)
            draw_landmarks(frame, landmarks)

        cv2.rectangle(frame, (0, 0), (350, 50), (0, 0, 0), -1)
        cv2.putText(frame, f"Pose: {pose_name}", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Yoga Pose Detection", frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()
