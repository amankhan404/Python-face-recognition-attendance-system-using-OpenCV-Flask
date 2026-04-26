import os
import cv2
import numpy as np
import sqlite3
import base64
import uuid
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")
MODEL_PATH = os.path.join(DATA_DIR, "models", "face_model.yml")
DB_PATH = os.path.join(DATA_DIR, "attendance.db")

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, "models"), exist_ok=True)

# ── Database ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            roll TEXT NOT NULL,
            label INTEGER UNIQUE NOT NULL,
            registered_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            attendance_id TEXT UNIQUE NOT NULL,
            student_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            roll TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            date TEXT NOT NULL
        )""")
        db.commit()

init_db()

# ── Face detector ──────────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()
model_loaded = False

def load_model():
    global model_loaded
    if os.path.exists(MODEL_PATH):
        recognizer.read(MODEL_PATH)
        model_loaded = True

load_model()

def decode_image(data_url: str) -> np.ndarray:
    """Convert base64 data URL → OpenCV BGR image."""
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def extract_face(img_bgr: np.ndarray):
    """Return (gray_face_roi, x,y,w,h) or None if no face found."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return gray[y:y+h, x:x+w], (x, y, w, h)

def retrain_model():
    """Retrain LBPH recognizer from saved face images."""
    global model_loaded
    faces, labels = [], []
    with get_db() as db:
        students = db.execute("SELECT label, student_id FROM students").fetchall()
    for student in students:
        label = student["label"]
        sid = student["student_id"]
        folder = os.path.join(FACES_DIR, sid)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.endswith(".jpg"):
                continue
            img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(label)
    if faces:
        recognizer.train(faces, np.array(labels))
        recognizer.save(MODEL_PATH)
        model_loaded = True

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

# 1) REGISTER STUDENT
@app.route("/api/register", methods=["POST"])
def register():
    data = request.json
    name = data.get("name", "").strip()
    roll = data.get("roll", "").strip()
    frames = data.get("frames", [])   # list of base64 data URLs

    if not name or not roll:
        return jsonify(success=False, message="Name and Roll Number are required.")
    if len(frames) < 5:
        return jsonify(success=False, message="Please capture at least 5 face samples.")

    # Check duplicate roll
    with get_db() as db:
        existing = db.execute("SELECT id FROM students WHERE roll=?", (roll,)).fetchone()
        if existing:
            return jsonify(success=False, message=f"Roll number '{roll}' is already registered.")

        # Assign next label
        max_label = db.execute("SELECT MAX(label) as ml FROM students").fetchone()["ml"]
        label = (max_label or 0) + 1

    student_id = str(uuid.uuid4())[:8].upper()
    folder = os.path.join(FACES_DIR, student_id)
    os.makedirs(folder, exist_ok=True)

    saved = 0
    for i, frame in enumerate(frames):
        img = decode_image(frame)
        face_roi, _ = extract_face(img)
        if face_roi is not None:
            cv2.imwrite(os.path.join(folder, f"{i}.jpg"), face_roi)
            saved += 1

    if saved < 3:
        return jsonify(success=False, message="Could not detect enough clear face samples. Please retry in better lighting.")

    with get_db() as db:
        db.execute(
            "INSERT INTO students (student_id, name, roll, label, registered_at) VALUES (?,?,?,?,?)",
            (student_id, name, roll, label, datetime.now().isoformat())
        )
        db.commit()

    retrain_model()
    return jsonify(success=True, message=f"Student '{name}' registered successfully!", student_id=student_id)


# 2) MARK ATTENDANCE
@app.route("/api/mark_attendance", methods=["POST"])
def mark_attendance():
    global model_loaded
    data = request.json
    frame = data.get("frame")

    if not model_loaded:
        return jsonify(success=False, message="No students registered yet. Please register first.")

    img = decode_image(frame)
    face_roi, bbox = extract_face(img)
    if face_roi is None:
        return jsonify(success=False, message="No face detected. Please look at the camera clearly.")

    label, confidence = recognizer.predict(face_roi)
    # LBPH: lower confidence = better match; threshold ~80
    if confidence > 80:
        return jsonify(success=False, message=f"Face not recognized (confidence: {confidence:.1f}). Not in the system.")

    with get_db() as db:
        student = db.execute("SELECT * FROM students WHERE label=?", (label,)).fetchone()
        if not student:
            return jsonify(success=False, message="Face matched but student record not found.")

        now = datetime.now()
        today = now.strftime("%Y-%m-%d")

        # Prevent duplicate on same day
        already = db.execute(
            "SELECT id FROM attendance WHERE student_id=? AND date=?",
            (student["student_id"], today)
        ).fetchone()
        if already:
            return jsonify(
                success=False,
                message=f"Attendance already marked for {student['name']} today.",
                already_marked=True,
                student_name=student["name"]
            )

        attendance_id = "ATT-" + str(uuid.uuid4())[:6].upper()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

        db.execute(
            "INSERT INTO attendance (attendance_id, student_id, student_name, roll, timestamp, date) VALUES (?,?,?,?,?,?)",
            (attendance_id, student["student_id"], student["name"], student["roll"], timestamp, today)
        )
        db.commit()

    return jsonify(
        success=True,
        message=f"Attendance marked for {student['name']}!",
        attendance_id=attendance_id,
        student_name=student["name"],
        roll=student["roll"],
        timestamp=timestamp,
        confidence=round(confidence, 2)
    )


# 3) CHECK ATTENDANCE BY ID
@app.route("/api/check_attendance", methods=["POST"])
def check_attendance():
    data = request.json
    att_id = data.get("attendance_id", "").strip().upper()

    if not att_id:
        return jsonify(success=False, message="Please enter an Attendance ID.")

    with get_db() as db:
        record = db.execute("SELECT * FROM attendance WHERE attendance_id=?", (att_id,)).fetchone()

    if not record:
        return jsonify(success=False, message=f"No attendance record found for ID: {att_id}")

    return jsonify(
        success=True,
        attendance_id=record["attendance_id"],
        student_name=record["student_name"],
        roll=record["roll"],
        timestamp=record["timestamp"],
        date=record["date"]
    )


# 4) ALL ATTENDANCE (bonus)
@app.route("/api/attendance_log", methods=["GET"])
def attendance_log():
    date = request.args.get("date", datetime.now().strftime("%Y-%m-%d"))
    with get_db() as db:
        records = db.execute(
            "SELECT * FROM attendance WHERE date=? ORDER BY timestamp DESC", (date,)
        ).fetchall()
    return jsonify(records=[dict(r) for r in records], date=date)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
