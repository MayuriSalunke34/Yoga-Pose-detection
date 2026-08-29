This is a Computer Vision project where I built a system that automatically recognizes which yoga pose a person is performing, using a camera or a photo. For this, I used a tool called MediaPipe, which is a deep learning model that can identify 33 different points on a person's body (shoulders, elbows, wrists, hips, knees, ankles, etc.) — this is the same kind of technology used in many phone camera apps for body/face detection.

Once these 33 points are detected, I used angle calculation (basic trigonometry) to compute the angle at each joint — like the angle at the knee, the angle at the shoulder, and so on. Based on these angles, the system decides whether the person is doing a Tree Pose, Warrior Pose, Downward Dog, or T-Pose.

Why this project is useful: While practicing yoga at home, it's hard to know if your posture is correct. This system automatically tells you whether your pose is right, so you get some guidance even without a professional trainer around.

Tools used: Python, OpenCV (for handling camera/images), MediaPipe (deep learning-based body detection), NumPy (for calculations).
