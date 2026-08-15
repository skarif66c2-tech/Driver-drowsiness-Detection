import threading
import platform
import sys
import time
from tkinter import *
import tkinter
from tkinter import messagebox, font
from scipy.spatial import distance as dist
from imutils import face_utils
import numpy as np
import imutils
import dlib
import cv2

# ----- cross-platform alarm backend -----
SYSTEM = platform.system()  # "Windows", "Darwin" (macOS), "Linux"

if SYSTEM == "Windows":
    import winsound

    def beep_once():
        winsound.Beep(2500, 500)

elif SYSTEM == "Darwin":
    import os

    def beep_once():
        # macOS: use the built-in "say"-free system alert sound
        os.system("afplay /System/Library/Sounds/Sosumi.aiff")

else:
    import os

    def beep_once():
        # Linux: terminal bell as a fallback (works in most terminals/desktops)
        sys.stdout.write("\a")
        sys.stdout.flush()
        os.system('paplay /usr/share/sounds/freedesktop/stereo/dialog-warning.oga 2>/dev/null || beep 2>/dev/null')


BG_DARK      = "#0f1117"
BG_PANEL     = "#171a23"
BG_CARD      = "#1e2230"
ACCENT       = "#6366f1"   # indigo
ACCENT_HOVER = "#4f46e5"
SUCCESS      = "#22c55e"
DANGER       = "#ef4444"
WARNING      = "#f59e0b"
TEXT_PRIMARY = "#f3f4f6"
TEXT_MUTED   = "#9ca3af"
BORDER       = "#2a2f3f"

# ================= MAIN WINDOW =================

main = tkinter.Tk()
main.title("Driver Drowsiness Detection System")
main.geometry("960x640")
main.configure(bg=BG_DARK)
main.resizable(True, True)
main.minsize(820, 560)

# Pick the best-looking modern font actually available on this system,
# falling back gracefully if it isn't installed.
def pick_font():
    available = set(font.families())
    preferred = ["Poppins", "Montserrat", "Inter", "Nunito Sans",
                 "Segoe UI Semibold", "Segoe UI", "Calibri", "Helvetica Neue"]
    for name in preferred:
        if name in available:
            return name
    return "Helvetica"

FONT_FAMILY = pick_font()

# ================= FUNCTIONS =================

def EAR(drivereye):
    point1 = dist.euclidean(drivereye[1], drivereye[5])
    point2 = dist.euclidean(drivereye[2], drivereye[4])
    distance = dist.euclidean(drivereye[0], drivereye[3])
    ear_aspect_ratio = (point1 + point2) / (2.0 * distance)
    return ear_aspect_ratio


def MOR(drivermouth):
    point = dist.euclidean(drivermouth[0], drivermouth[6])
    point1 = dist.euclidean(drivermouth[2], drivermouth[10])
    point2 = dist.euclidean(drivermouth[4], drivermouth[8])
    Ypoint = (point1 + point2) / 2.0
    mouth_aspect_ratio = Ypoint / point
    return mouth_aspect_ratio


alarm_event = threading.Event()


def play_alarm():

    while alarm_event.is_set():
        beep_once()
        time.sleep(0.05)  # tiny gap so the event can be checked promptly


def set_status(text, color, dot=None):
    statuslabel.config(text=text, fg=color)
    if dot is not None:
        status_dot.config(fg=color)


def startMonitoring():

    pathlabel.config(text="Webcam Connected Successfully", fg=SUCCESS)
    conn_dot.config(fg=SUCCESS)
    set_status("● Monitoring Active", SUCCESS, dot=True)
    start_btn.config(state=DISABLED, bg="#374151", text="⏳ Monitoring...")

    webcamera = cv2.VideoCapture(0)

    svm_predictor_path = 'SVMclassifier.dat'

    EYE_AR_THRESH = 0.25
    EYE_AR_CONSEC_FRAMES = 10
    MOU_AR_THRESH = 0.75

    COUNTER = 0
    yawnStatus = False
    yawns = 0

    svm_detector = dlib.get_frontal_face_detector()
    svm_predictor = dlib.shape_predictor(svm_predictor_path)

    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

    while True:

        ret, frame = webcamera.read()

        if not ret:
            break

        frame = imutils.resize(frame, width=800)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        prev_yawn_status = yawnStatus
        rects = svm_detector(gray, 0)

        for rect in rects:

            shape = svm_predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)

            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth = shape[mStart:mEnd]

            leftEAR = EAR(leftEye)
            rightEAR = EAR(rightEye)
            mouEAR = MOR(mouth)

            ear = (leftEAR + rightEAR) / 2.0

            leftEyeHull = cv2.convexHull(leftEye)
            rightEyeHull = cv2.convexHull(rightEye)
            mouthHull = cv2.convexHull(mouth)

            cv2.drawContours(frame, [leftEyeHull], -1, (99, 102, 241), 1)
            cv2.drawContours(frame, [rightEyeHull], -1, (99, 102, 241), 1)
            cv2.drawContours(frame, [mouthHull], -1, (34, 197, 94), 1)

            if ear < EYE_AR_THRESH:
                COUNTER += 1

                cv2.putText(frame, "Eyes Closed", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if COUNTER >= EYE_AR_CONSEC_FRAMES:

                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

                    if not alarm_event.is_set():
                        alarm_event.set()
                        alarm_thread = threading.Thread(target=play_alarm, daemon=True)
                        alarm_thread.start()
            else:
                COUNTER = 0
                alarm_event.clear()  # eyes open again -> stop the alarm immediately
                cv2.putText(frame, "Eyes Open", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if mouEAR > MOU_AR_THRESH:
                cv2.putText(frame, "Yawning Detected!", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                yawnStatus = True
            else:
                yawnStatus = False

            if prev_yawn_status and not yawnStatus:
                yawns += 1

            cv2.putText(frame, f"EAR: {ear:.2f}", (600, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR: {mouEAR:.2f}", (600, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Yawns: {yawns}", (600, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Driver Drowsiness Monitoring", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    webcamera.release()
    cv2.destroyAllWindows()
    alarm_event.clear()

    set_status("● Monitoring Stopped", DANGER, dot=True)
    start_btn.config(state=NORMAL, bg=ACCENT, text="▶  Start Monitoring")


def on_enter(e):
    if start_btn["state"] != DISABLED:
        start_btn.config(bg=ACCENT_HOVER)


def on_leave(e):
    if start_btn["state"] != DISABLED:
        start_btn.config(bg=ACCENT)


# ================= HEADER =================

header = Frame(main, bg=BG_PANEL, height=100)
header.pack(fill="x")
header.pack_propagate(False)

header_inner = Frame(header, bg=BG_PANEL)
header_inner.pack(expand=True)

title = Label(
    header_inner,
    text="🚗  Driver Drowsiness Detection",
    bg=BG_PANEL,
    fg=TEXT_PRIMARY,
    font=(FONT_FAMILY, 22, "bold")
)
title.pack(pady=(18, 2))

subtitle = Label(
    header_inner,
    text="Real-time monitoring powered by Computer Vision & Machine Learning",
    bg=BG_PANEL,
    fg=TEXT_MUTED,
    font=(FONT_FAMILY, 11)
)
subtitle.pack()

# thin accent line under header
Frame(main, bg=ACCENT, height=3).pack(fill="x")

# ================= BODY =================

body = Frame(main, bg=BG_DARK)
body.pack(fill="both", expand=True, padx=40, pady=30)

# ----- Dashboard Card -----
dashboard = Frame(body, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
dashboard.pack(fill="x", pady=(0, 20))

dash_inner = Frame(dashboard, bg=BG_CARD)
dash_inner.pack(fill="x", padx=30, pady=25)

Label(
    dash_inner,
    text="Monitoring Dashboard",
    bg=BG_CARD,
    fg=TEXT_PRIMARY,
    font=(FONT_FAMILY, 16, "bold")
).pack(anchor="w")

Label(
    dash_inner,
    text="Live status of the detection engine",
    bg=BG_CARD,
    fg=TEXT_MUTED,
    font=(FONT_FAMILY, 10)
).pack(anchor="w", pady=(0, 18))

# status row
status_row = Frame(dash_inner, bg=BG_CARD)
status_row.pack(fill="x", pady=4)

status_dot = Label(status_row, text="●", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_FAMILY, 14))
status_dot.pack(side="left")

statuslabel = Label(
    status_row,
    text="Ready",
    bg=BG_CARD,
    fg=TEXT_MUTED,
    font=(FONT_FAMILY, 13, "bold")
)
statuslabel.pack(side="left", padx=(8, 0))

# connection row
conn_row = Frame(dash_inner, bg=BG_CARD)
conn_row.pack(fill="x", pady=(10, 0))

conn_dot = Label(conn_row, text="●", bg=BG_CARD, fg=WARNING, font=(FONT_FAMILY, 14))
conn_dot.pack(side="left")

pathlabel = Label(
    conn_row,
    text="Webcam Not Connected",
    bg=BG_CARD,
    fg=WARNING,
    font=(FONT_FAMILY, 12)
)
pathlabel.pack(side="left", padx=(8, 0))

# ----- Info Cards Row -----
info_row = Frame(body, bg=BG_DARK)
info_row.pack(fill="x", pady=(0, 20))

def make_info_card(parent, icon, title_text, desc_text):
    card = Frame(parent, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    inner = Frame(card, bg=BG_CARD)
    inner.pack(padx=20, pady=18, fill="both", expand=True)
    Label(inner, text=icon, bg=BG_CARD, fg=ACCENT, font=(FONT_FAMILY, 20)).pack(anchor="w")
    Label(inner, text=title_text, bg=BG_CARD, fg=TEXT_PRIMARY,
          font=(FONT_FAMILY, 12, "bold")).pack(anchor="w", pady=(8, 2))
    Label(inner, text=desc_text, bg=BG_CARD, fg=TEXT_MUTED,
          font=(FONT_FAMILY, 9), wraplength=180, justify="left").pack(anchor="w")
    return card

card1 = make_info_card(info_row, "👁", "Eye Tracking", "Detects prolonged eye closure using EAR analysis.")
card2 = make_info_card(info_row, "😮", "Yawn Detection", "Tracks mouth aspect ratio to flag yawning.")
card3 = make_info_card(info_row, "🔔", "Smart Alerts", "Plays an instant audio alarm on drowsiness signs.")

card1.pack(side="left", fill="both", expand=True, padx=(0, 10))
card2.pack(side="left", fill="both", expand=True, padx=10)
card3.pack(side="left", fill="both", expand=True, padx=(10, 0))

# ----- Start Button -----
btn_row = Frame(body, bg=BG_DARK)
btn_row.pack(pady=10)

start_btn = Button(
    btn_row,
    text="▶  Start Monitoring",
    command=startMonitoring,
    bg=ACCENT,
    fg="white",
    activebackground=ACCENT_HOVER,
    activeforeground="white",
    font=(FONT_FAMILY, 14, "bold"),
    width=24,
    height=2,
    relief="flat",
    bd=0,
    cursor="hand2"
)
start_btn.pack()
start_btn.bind("<Enter>", on_enter)
start_btn.bind("<Leave>", on_leave)

hint = Label(
    body,
    text="Press “q” inside the camera window to stop monitoring",
    bg=BG_DARK,
    fg=TEXT_MUTED,
    font=(FONT_FAMILY, 9, "italic")
)
hint.pack(pady=(6, 0))

# ================= FOOTER =================

footer = Frame(main, bg=BG_PANEL, height=36)
footer.pack(fill="x", side="bottom")
footer.pack_propagate(False)

Label(
    footer,
    text="Powered by Python  •  OpenCV  •  Dlib  •  Machine Learning",
    bg=BG_PANEL,
    fg=TEXT_MUTED,
    font=(FONT_FAMILY, 9)
).pack(expand=True)

main.mainloop()