from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time

app = Flask(__name__)

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]

LEFT_EYE_TOP = 159
LEFT_EYEBROW = 65
RIGHT_EYE_TOP = 386
RIGHT_EYEBROW = 295

EAR_THRESHOLD = 0.18
BROW_THRESHOLD = 0.048
LOCK_TIME = 1.5

cap = cv2.VideoCapture(0)
camera_running = False
closed_frames = 0
last_action = 0

def eye_ratio(lm, eye):
    v1 = np.linalg.norm([lm[eye[1]].x-lm[eye[5]].x, lm[eye[1]].y-lm[eye[5]].y])
    v2 = np.linalg.norm([lm[eye[2]].x-lm[eye[4]].x, lm[eye[2]].y-lm[eye[4]].y])
    h  = np.linalg.norm([lm[eye[0]].x-lm[eye[3]].x, lm[eye[0]].y-lm[eye[3]].y])
    return (v1+v2)/(2*h)

def brow_ratio(lm):
    l = np.linalg.norm([lm[159].x-lm[65].x, lm[159].y-lm[65].y])
    r = np.linalg.norm([lm[386].x-lm[295].x, lm[386].y-lm[295].y])
    return (l+r)/2

def generate_frames():
    global closed_frames, last_action

    while True:
        if not camera_running:
            time.sleep(0.1)
            continue

        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            now = time.time()

            ear = (eye_ratio(lm, LEFT_EYE) + eye_ratio(lm, RIGHT_EYE)) / 2

            if ear < EAR_THRESHOLD:
                closed_frames += 1
            else:
                if closed_frames >= 3:
                    pyautogui.scroll(-600)
                    last_action = now
                closed_frames = 0

            brow = brow_ratio(lm)
            if (now - last_action) > LOCK_TIME and brow > BROW_THRESHOLD:
                pyautogui.scroll(600)
                last_action = now

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start')
def start():
    global camera_running
    camera_running = True
    return jsonify({"status": "started"})

@app.route('/stop')
def stop():
    global camera_running
    camera_running = False
    return jsonify({"status": "stopped"})

if __name__ == "__main__":
    app.run()
