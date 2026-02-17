import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import torch
import torch.nn as nn
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# ======================
# CONFIG
# ======================
MODEL_PATH = r"C:\Users\HP\Desktop\GuardianEye2\pose_landmarker_lite.task"
ACTION_MODEL_PATH = r"C:\Users\HP\Desktop\GuardianEye2\1094314355-preview.mp4"
USE_WEBCAM = False
VIDEO_PATH = r"C:\Users\HP\Desktop\GuardianEye2\1106382651-preview.mp4"

MAX_PEOPLE = 5
T = 30                # use 30 for testing, switch to 60 later
MATCH_DISTANCE = 80
MAX_MISSED = 15       # frames to keep a person without detection

# Smoothing & persistence
SMOOTH_ALPHA = 0.7
MIN_SWITCH_SEC = 2.0

CLASS_NAMES = ["lying", "sleeping", "fighting", "hanging"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================
# Action Model
# ======================
class TCN(nn.Module):
    def __init__(self, D, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(D, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, D, T)
        x = self.net(x)
        x = self.head(x)
        return x

action_model = None

# ======================
# Pose Landmarker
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
# Video
# ======================
cap = cv2.VideoCapture(0 if USE_WEBCAM else VIDEO_PATH)
if not cap.isOpened():
    print("❌ Cannot open video source")
    exit(1)
print("✅ Video source opened")

# ======================
# Helpers
# ======================
def distance(p1, p2):
    return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def compute_center(keypoints, frame_shape):
    h, w, _ = frame_shape
    xs = [int(lm.x * w) for lm in keypoints]
    ys = [int(lm.y * h) for lm in keypoints]
    return (int(sum(xs)/len(xs)), int(sum(ys)/len(ys)))

def normalize_skeleton(keypoints):
    pts = np.array([[lm.x, lm.y] for lm in keypoints], dtype=np.float32)
    try:
        root = (pts[23] + pts[24]) / 2.0
    except:
        root = pts.mean(axis=0)
    pts = pts - root
    try:
        scale = np.linalg.norm(pts[11] - pts[12])
    except:
        scale = np.std(pts) + 1e-6
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale
    return pts.reshape(-1)  # (66,)

# ======================
# Tracking State
# ======================
next_person_id = 0
persons = {}

def init_person(center):
    return {
        "center": center,
        "buffer": deque(maxlen=T),
        "prev_pos": None,
        "ema_probs": None,
        "label": "Collecting...",
        "last_switch_time": time.time(),
        "missed": 0
    }

# ======================
# Main Loop
# ======================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ End of stream")
        break

    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect(mp_image)

    # Mark all as missed
    for pid in persons:
        persons[pid]["missed"] += 1

    if result.pose_landmarks:
        for keypoints in result.pose_landmarks:
            center = compute_center(keypoints, frame.shape)

            # Draw skeleton
            h, w, _ = frame.shape
            for lm in keypoints:
                cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 3, (0,255,0), -1)
            cv2.circle(frame, center, 6, (0,0,255), -1)

            # Match ID
            matched_id = None
            min_dist = 1e9
            for pid, pdata in persons.items():
                d = distance(center, pdata["center"])
                if d < min_dist and d < MATCH_DISTANCE:
                    min_dist = d
                    matched_id = pid

            if matched_id is None:
                pid = next_person_id
                next_person_id += 1
                persons[pid] = init_person(center)
            else:
                pid = matched_id
                persons[pid]["center"] = center
                persons[pid]["missed"] = 0

            # Build feature
            pos = normalize_skeleton(keypoints)
            if persons[pid]["prev_pos"] is None:
                vel = np.zeros_like(pos)
            else:
                vel = pos - persons[pid]["prev_pos"]

            feat = np.concatenate([pos, vel], axis=0).astype(np.float32)
            persons[pid]["prev_pos"] = pos
            persons[pid]["buffer"].append(feat)

            label = persons[pid]["label"]

            # Inference
            if len(persons[pid]["buffer"]) == T:
                seq = np.stack(persons[pid]["buffer"], axis=0)
                x = torch.from_numpy(seq).unsqueeze(0).to(DEVICE)

                if action_model is None:
                    D = x.shape[2]
                    action_model = TCN(D, len(CLASS_NAMES)).to(DEVICE)
                    action_model.load_state_dict(torch.load(ACTION_MODEL_PATH, map_location=DEVICE))
                    action_model.eval()
                    print("✅ Action model loaded")

                with torch.no_grad():
                    logits = action_model(x)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

                # EMA
                if persons[pid]["ema_probs"] is None:
                    ema = probs
                else:
                    ema = SMOOTH_ALPHA * persons[pid]["ema_probs"] + (1-SMOOTH_ALPHA) * probs
                persons[pid]["ema_probs"] = ema

                new_label = CLASS_NAMES[int(np.argmax(ema))]
                now = time.time()
                if new_label != persons[pid]["label"]:
                    if (now - persons[pid]["last_switch_time"]) >= MIN_SWITCH_SEC:
                        persons[pid]["label"] = new_label
                        persons[pid]["last_switch_time"] = now
                else:
                    persons[pid]["last_switch_time"] = now

                label = persons[pid]["label"]
            else:
                label = "Collecting..."

            # Draw text
            cv2.putText(frame, f"ID {pid}: {label}", (center[0]+10, center[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            cv2.putText(frame, f"Len {len(persons[pid]['buffer'])}",
                        (center[0]+10, center[1]+15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    # Remove stale persons
    to_delete = [pid for pid, p in persons.items() if p["missed"] > MAX_MISSED]
    for pid in to_delete:
        del persons[pid]

    cv2.imshow("GuardianEye - Action Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
