import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ======================
# CONFIG
# ======================
DATASET_DIR = "dataset"
OUT_DIR = "skeletons"
MODEL_PATH = "pose_landmarker_lite.task"
MAX_PEOPLE = 1

os.makedirs(OUT_DIR, exist_ok=True)

# ======================
# Create Pose Landmarker
# ======================
BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=MAX_PEOPLE
)

landmarker = PoseLandmarker.create_from_options(options)

# ======================
# Helpers
# ======================
def normalize_skeleton(keypoints):
    pts = np.array([[lm.x, lm.y] for lm in keypoints], dtype=np.float32)

    # Root = hips mean (23,24) fallback to mean
    try:
        root = (pts[23] + pts[24]) / 2.0
    except:
        root = pts.mean(axis=0)

    pts = pts - root

    # Scale = shoulder distance (11,12)
    try:
        scale = np.linalg.norm(pts[11] - pts[12])
    except:
        scale = np.std(pts) + 1e-6

    if scale < 1e-6:
        scale = 1.0

    pts = pts / scale
    return pts.reshape(-1)  # (66,)

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Cannot open:", video_path)
        return None

    features = []
    prev_pos = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = landmarker.detect(mp_image)

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            keypoints = result.pose_landmarks[0]
            pos = normalize_skeleton(keypoints)  # (66,)

            if prev_pos is None:
                vel = np.zeros_like(pos)
            else:
                vel = pos - prev_pos

            feat = np.concatenate([pos, vel], axis=0)  # (132,)
            features.append(feat)

            prev_pos = pos

    cap.release()

    if len(features) == 0:
        print("⚠️ No poses found in:", video_path)
        return None

    return np.stack(features, axis=0)  # (N, 132)

# ======================
# Main Loop
# ======================
for class_name in os.listdir(DATASET_DIR):
    class_dir = os.path.join(DATASET_DIR, class_name)
    if not os.path.isdir(class_dir):
        continue

    print("📁 Processing class:", class_name)

    for fname in os.listdir(class_dir):
        if not fname.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            continue

        video_path = os.path.join(class_dir, fname)
        print("  ▶", video_path)

        feats = process_video(video_path)
        if feats is None:
            continue

        out_name = f"{class_name}__{os.path.splitext(fname)[0]}.npy"
        out_path = os.path.join(OUT_DIR, out_name)
        np.save(out_path, feats)

        print("    ✅ Saved:", out_path, "shape:", feats.shape)

print("🎉 Done. Skeleton files saved in:", OUT_DIR)
