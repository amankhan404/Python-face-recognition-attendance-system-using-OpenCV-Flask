# 👁Python Face Recognition Attendance System

A Python web-based attendance system using **OpenCV LBPH Face Recognizer** Design And Developed By Aman Khan

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** Make sure you have `opencv-contrib-python` (not just `opencv-python`) — it includes the `cv2.face` LBPH recognizer.

### 2. Run the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

---

## 📦 Project Structure

```
face_attendance/
├── app.py                  # Flask backend + face recognition logic
├── requirements.txt
├── templates/
│   └── index.html          # Full UI (dark, modern, single page)
└── data/
    ├── attendance.db       # SQLite database (auto-created)
    ├── faces/              # Saved face samples per student
    │   └── <student_id>/   # 0.jpg, 1.jpg, ...
    └── models/
        └── face_model.yml  # Trained LBPH model (auto-generated)
```

---

## 🎯 Features

### 1. Register Student
- Open camera → capture **5–10 face samples**
- Enter Name + Roll Number → click **Register**
- Model is retrained automatically

### 2. Mark Attendance
- Open camera → click **Mark Attendance**
- Face is recognized using LBPH
- **Attendance ID** + **timestamp** are generated
- Prevents duplicate attendance on the same day

### 3. Check Attendance
- Enter the **Attendance ID** (e.g., `ATT-A1B2C3`)
- Instantly verify student presence, timestamp, and date

### 4. View Log
- See all attendance records for any selected date

---

## ⚙️ How It Works

| Component | Technology |
|-----------|-----------|
| Face Detection | OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) |
| Face Recognition | OpenCV LBPH (`LBPHFaceRecognizer`) |
| Database | SQLite3 (built-in Python) |
| Web Server | Flask |
| Frontend | Vanilla HTML/CSS/JS (no framework) |

**LBPH Threshold:** Confidence < 80 = recognized, > 80 = unknown

---

## 💡 Tips for Best Accuracy
- Capture samples in **good lighting**
- Capture from **slightly different angles** (left, right, tilt)
- Capture **10 samples** for best recognition accuracy
- Retrain by re-registering if recognition is poor

---

## 🛠 Troubleshooting

**"No module named cv2.face"**
```bash
pip uninstall opencv-python && pip install opencv-contrib-python
```

**Camera not working in browser**
- Browser requires `localhost` or HTTPS for camera access
- Allow camera permission when prompted

**Recognition too strict/lenient**
- Edit `confidence > 80` threshold in `app.py` → `mark_attendance()`
- Lower threshold = stricter, Higher = more lenient
