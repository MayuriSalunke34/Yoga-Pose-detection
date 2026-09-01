"""
Yoga Pose Detection - Image Mode
----------------------------------
Detects body landmarks in a single image using MediaPipe's Pose Landmarker
(a deep-learning based pose estimation model) and classifies the yoga pose
being performed.

Before running, download the pose landmarker model (one-time step):
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
Save it in this folder as: pose_landmarker.task
(See README.md for the exact download command.)

Usage:
    python detect_image.py --image path/to/photo.jpg
"""
import argparse
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_classifier import classify_pose

MODEL_PATH = "pose_landmarker.task"


def build_detector():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def draw_landmarks(image_bgr, landmarks):
    h, w = image_bgr.shape[:2]
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image_bgr, (cx, cy), 4, (0, 255, 0), -1)
    return image_bgr


def main(image_path, output_path="output_result.jpg"):
    try:
        detector = build_detector()
    except Exception as e:
        print(f"Could not load model at '{MODEL_PATH}'. Did you download it? See README.md.\n{e}")
        return

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"Could not read image at: {image_path}")
        return

    mp_image = mp.Image.create_from_file(image_path)
    result = detector.detect(mp_image)

    if not result.pose_landmarks:
        print("No person / pose detected in this image.")
        return

    landmarks = result.pose_landmarks[0]  # first detected person
    pose_name, angles = classify_pose(landmarks, vision.PoseLandmark)

    draw_landmarks(image_bgr, landmarks)
    cv2.putText(image_bgr, f"Pose: {pose_name}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 128, 255), 2, cv2.LINE_AA)

    cv2.imwrite(output_path, image_bgr)
    print(f"Detected Pose: {pose_name}")
    print("Joint angles:", {k: round(v, 1) for k, v in angles.items()})
    print(f"Result saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect yoga pose from an image")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", default="output_result.jpg", help="Path to save output image")
    args = parser.parse_args()

    main(args.image, args.output)
