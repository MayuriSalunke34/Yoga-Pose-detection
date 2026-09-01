"""
Rule-based Yoga Pose Classifier
--------------------------------
Uses body joint angles (computed from MediaPipe Pose landmarks, which are
detected using a deep-learning pose-estimation model) to classify a person's
pose into one of: Tree Pose, Warrior II Pose, Downward Dog, T Pose, or Unknown.

You can easily extend this with more poses by adding new angle rules,
or replace this rule-based layer with a trained ML/DL classifier
(see train_pose_classifier.py) using the exported angle features.
"""
from utils import calculate_angle


def get_landmark_xy(landmarks, idx):
    lm = landmarks[idx]
    return [lm.x, lm.y]


def classify_pose(landmarks, PoseLandmark):
    """
    landmarks: list of NormalizedLandmark objects (from MediaPipe Tasks
               PoseLandmarker result, result.pose_landmarks[i]) with .x, .y
    PoseLandmark: the mediapipe.tasks.python.vision.PoseLandmark enum
                  (gives us index names like PoseLandmark.LEFT_SHOULDER)
    Returns: (pose_name: str, angles: dict)
    """
    L = PoseLandmark

    # Key joint coordinates
    l_shoulder = get_landmark_xy(landmarks, L.LEFT_SHOULDER.value)
    r_shoulder = get_landmark_xy(landmarks, L.RIGHT_SHOULDER.value)
    l_elbow = get_landmark_xy(landmarks, L.LEFT_ELBOW.value)
    r_elbow = get_landmark_xy(landmarks, L.RIGHT_ELBOW.value)
    l_wrist = get_landmark_xy(landmarks, L.LEFT_WRIST.value)
    r_wrist = get_landmark_xy(landmarks, L.RIGHT_WRIST.value)
    l_hip = get_landmark_xy(landmarks, L.LEFT_HIP.value)
    r_hip = get_landmark_xy(landmarks, L.RIGHT_HIP.value)
    l_knee = get_landmark_xy(landmarks, L.LEFT_KNEE.value)
    r_knee = get_landmark_xy(landmarks, L.RIGHT_KNEE.value)
    l_ankle = get_landmark_xy(landmarks, L.LEFT_ANKLE.value)
    r_ankle = get_landmark_xy(landmarks, L.RIGHT_ANKLE.value)

    # Angles
    l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
    r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
    l_shoulder_angle = calculate_angle(l_elbow, l_shoulder, l_hip)
    r_shoulder_angle = calculate_angle(r_elbow, r_shoulder, r_hip)
    l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
    r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
    l_hip_angle = calculate_angle(l_shoulder, l_hip, l_knee)
    r_hip_angle = calculate_angle(r_shoulder, r_hip, r_knee)

    angles = {
        "l_elbow": l_elbow_angle, "r_elbow": r_elbow_angle,
        "l_shoulder": l_shoulder_angle, "r_shoulder": r_shoulder_angle,
        "l_knee": l_knee_angle, "r_knee": r_knee_angle,
        "l_hip": l_hip_angle, "r_hip": r_hip_angle,
    }

    pose_name = "Unknown / Adjust Posture"

    # --- T Pose: arms straight out to sides, legs straight ---
    if (160 < l_elbow_angle <= 200 and 160 < r_elbow_angle <= 200 and
            80 < l_shoulder_angle < 110 and 80 < r_shoulder_angle < 110 and
            l_knee_angle > 160 and r_knee_angle > 160):
        pose_name = "T Pose"

    # --- Tree Pose: standing leg straight, other knee bent & raised, hands together above head ---
    elif ((l_knee_angle > 165 and 30 < r_knee_angle < 120) or
          (r_knee_angle > 165 and 30 < l_knee_angle < 120)):
        if l_elbow_angle > 150 and r_elbow_angle > 150:
            pose_name = "Tree Pose"

    # --- Warrior II Pose: front knee bent ~90, back leg straight, arms out straight ---
    elif (160 < l_elbow_angle <= 200 and 160 < r_elbow_angle <= 200 and
          80 < l_shoulder_angle < 110 and 80 < r_shoulder_angle < 110):
        if (80 < l_knee_angle < 120 and r_knee_angle > 160) or \
           (80 < r_knee_angle < 120 and l_knee_angle > 160):
            pose_name = "Warrior II Pose"

    # --- Downward Dog: hips raised, body forms an inverted V, knees & elbows fairly straight ---
    elif (l_hip_angle < 110 and r_hip_angle < 110 and
          l_knee_angle > 150 and r_knee_angle > 150 and
          l_elbow_angle > 150 and r_elbow_angle > 150):
        pose_name = "Downward Dog"

    return pose_name, angles
