# DLSTUDY
# 🤸 Trampoline Safety AI - YOLO11 Two-Person Detection System

A prototype AI system for trampoline facility safety, using YOLO11 object detection and tracking on Google Colab to automatically detect when two or more people are on a trampoline.

> 📝 Created as part of a report for The University of Tokyo Matsuo-Iwasawa Lab's "Deep Learning Foundations" course (Lecture 1 assignment)

---

## 📽️ What it does

- **Real-time detection and tracking** of people and balls on a trampoline
- **Triggers a warning** when 2 or more people are detected (ball play is treated as normal)
- **Automatic screenshot capture** at the exact moment a warning occurs (event-driven capture)
- **Track Memory logic** to handle temporary detection losses during acrobatic moves (e.g., flips)

---

## 🎯 Background

I run a trampoline and gymnastics school in Japan. **Two-person usage of a trampoline is a serious safety hazard** that can lead to severe injuries. Since it's not realistic for instructors to keep their eyes on every trampoline at all times, I wanted to explore whether AI could automate this safety monitoring.

When I started the DL Foundations course at The University of Tokyo's Matsuo-Iwasawa Lab, I used the first assignment as an opportunity to prototype this idea.

---

## 🛠️ Tech Stack

| Item | Details |
|---|---|
| Model | YOLO11n (Ultralytics) |
| Pretrained on | COCO dataset (80 classes) |
| Tracking algorithm | ByteTrack |
| Runtime | Google Colab (T4 GPU) |
| Language | Python 3.x |

---

## 📊 Results

### Input video
- Length: 59.6 seconds / 30 FPS / 1,787 frames
- Content: Solo jumping → Two people (intrusion) × 2 → Ball play & acrobatic moves

### Detection results (Track Memory 0.7s version)

| Frame range | Situation | Verdict |
|---|---|---|
| 0-70 | Solo jumping | ✅ OK |
| 74-134 | First two-person incident | ⚠️ Warning |
| 140-220 | Back to solo | ✅ OK |
| 221-284 | Second two-person incident | ⚠️ Warning |
| 285-585 | Solo jumping / flips / ball play | ✅ OK |

**Successfully detected both real two-person incidents with zero false positives.**

---

## 🔬 The Interesting Part: Tuning the Track Memory Logic

While reviewing the detection logs, I noticed that **person detection was failing during acrobatic moves (e.g., front flips) and when part of the body was cut off by the frame edge**.

To compensate, I added a **Track Memory** mechanism: any person ID seen within the last N seconds is considered "still there."

Initially I set the memory duration to 2.0 seconds—but this caused **2 false alarms** due to an ID Switch problem (when a tracked person is lost and then reacquired, the tracker assigns a new ID, and both the remembered old ID and the new ID get counted, leading to a false "2 people" detection).

I iteratively shortened the memory duration to find the sweet spot:

| Memory duration | Warning events | False positives |
|---|---|---|
| 2.0s | 4 | 2 |
| 1.0s | 3 | 1 |
| **0.7s** | **2** | **0** ✅ |

The experience of **"solving one problem only to create another"** was a valuable lesson in the realities of applied AI development.

---

## 🚀 How to Use

### Prerequisites
- A Google account (for Colab + Drive)
- No API keys needed (local inference only)

### Steps
1. Open `DL-1YKitYOLO.ipynb` in Google Colab
2. Set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Upload your video to Google Drive
4. Update the video path in cell 3
5. Run all cells from top to bottom

### Core code snippet

~~~python
from ultralytics import YOLO
model = YOLO('yolo11n.pt')

results = model.track(
    source=video_path,
    persist=True,
    classes=[0, 32],          # person and sports ball only
    tracker="bytetrack.yaml",
    vid_stride=2,
    conf=0.3
)
~~~

---

## 💡 Future Work

### Short-term (for next learning sessions)
- **Fundamental fixes for ID Switch**: spatial consistency checks, ReID (re-identification) model integration, Kalman filter-based trajectory prediction
- **Fine-tuning on custom data**: enable detection of trampolines, vault boxes, gymnastics mats, and other facility equipment
- **Age-group classification**: distinguish adults, children, and babies based on bounding box size or Pose Estimation, enabling multi-tier alerts (e.g., immediate alert when a baby approaches an adult jumper)

### Long-term (business deployment)
- **Edge device deployment**: Raspberry Pi 5 (~$150) or Jetson Orin Nano (~$500) for always-on operation
- **Facility-wide monitoring**: simultaneous coverage of multiple trampolines
- **SaaS offering**: scalable deployment to other sports facilities across the region

---

## 📚 References

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [YOLO11 Release Notes](https://docs.ultralytics.com/models/yolo11/)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)

---

## 👤 Author

**Yuko Kitagawa (ゆうころ / Yukoro)**

- Owner, Island Sports Club Kitagawa (trampoline & gymnastics school in Kagoshima, Japan)
- AI Personality Designer, Ortiz AI Partners
- Excellence Award, The University of Tokyo Matsuo-Iwasawa Lab LLM Course

---

## 📄 License

MIT License
