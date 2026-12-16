import cv2
import numpy as np
import serial
import threading
import json
import time
import sys
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SERIAL_PORT = "COM5"          # change to your ESP32's port
BAUD_RATE = 115200
CAMERA_INDEX = 0
TRACK_MODE = "phone"           # "phone" = brightest light in the frame (night), "image" = toy car photo
BRIGHT_THRESHOLD = 230         # phone mode: pixel brightness 0-255 that counts as the phone light
MIN_BLOB_AREA = 25             # phone mode: smallest bright blob in pixels
MAX_BLOB_AREA = 4000           # phone mode: ignore huge bright areas (windows, lamps, screens)
CALIB_SECONDS = 2.0            # phone mode: at start (and on key 'c') learn the room lights, phone flash OFF
IGNORE_GROW = 21               # pixels to grow around each room light so its glow is ignored too
EXPOSURE = None                # try -6 (Windows) to darken the picture so only very bright things show; None = leave alone
MIRROR = False                 # set True if the headlight dims the wrong side of the car
BLINK_MIN_OFF = 0.15           # phone flash must be off at least this long (s) to count as a blink
BLINK_MAX_OFF = 1.0            # ...and back on within this long (s)
BLINK_COUNT = 2                # how many times the headlights flash
BLINK_STEP = 0.12              # seconds per off / on phase of the headlight flash
TEMPLATE_PATH = "toy_car.png"  # photo of the toy car to track
NUM_COLUMNS = 8                # one column per LED on the 8-LED headlight strips
HTTP_PORT = 8000               # dashboard at http://localhost:8000
DASHBOARD = "Matrix_headlight_dashboard.html"
MIN_INLIERS = 8                # feature matches needed to accept a detection
HOLD_FRAMES = 8                # keep the last position this many frames after losing the car
USE_SERIAL = "--no-serial" not in sys.argv

lock = threading.Lock()
state = {"tracking": False, "box": None, "cols": [False] * NUM_COLUMNS,
         "mask": "1" * NUM_COLUMNS, "esp": {}}
latest_jpg = b""
car_on = True                   # car lights ON / OFF, set from the dashboard
roof_bright = 100               # roof bar brightness 0-100, set from the dashboard
blip_delta = 300                # lux above the room light that triggers a blip, set from the dashboard
last_rx = 0.0                  # time of the last status line from the ESP32
manual = {"mask": None, "at": 0.0}   # mask posted by the dashboard in simulator modes


class CarLocator:
    def __init__(self, template_gray):
        self.sift = cv2.SIFT_create()
        self.kp_t, self.des_t = self.sift.detectAndCompute(template_gray, None)
        h, w = template_gray.shape
        self.corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        self.bf = cv2.BFMatcher()

    def locate(self, gray):
        """Returns (x1, y1, x2, y2) normalised 0..1, or None."""
        kp, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(kp) < 2 or self.des_t is None:
            return None
        pairs = [p for p in self.bf.knnMatch(self.des_t, des, k=2) if len(p) == 2]
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        if len(good) < MIN_INLIERS:
            return None
        src = np.float32([self.kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None or int(inl.sum()) < MIN_INLIERS:
            return None
        pts = cv2.perspectiveTransform(self.corners, H).reshape(-1, 2)
        h, w = gray.shape
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        x1, x2 = np.clip([x1 / w, x2 / w], 0, 1)
        y1, y2 = np.clip([y1 / h, y2 / h], 0, 1)
        if x2 - x1 < 0.01 or y2 - y1 < 0.01:
            return None
        return float(x1), float(y1), float(x2), float(y2)


def bright_mask(gray, thr):
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    return cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)[1]


def locate_bright(gray, near=None, ignore=None):
    """Phone flashlight: a small, very bright blob. If `near` (x, y normalised) is given, the blob
    closest to it wins, so the tracker sticks to your phone instead of jumping to other lights.
    Returns (x1, y1, x2, y2) normalised 0..1, or None."""
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blur, BRIGHT_THRESHOLD, 255, cv2.THRESH_BINARY)
    if ignore is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(ignore))   # room lights learned at calibration
    mask = cv2.dilate(mask, None, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if MIN_BLOB_AREA <= cv2.contourArea(c) <= MAX_BLOB_AREA]
    if not cnts:
        return None
    H, W = gray.shape
    if near is None:
        best = max(cnts, key=cv2.contourArea)
    else:
        def dist(c):
            bx, by, bw, bh = cv2.boundingRect(c)
            return np.hypot((bx + bw / 2) / W - near[0], (by + bh / 2) / H - near[1])
        best = min(cnts, key=dist)
    x, y, w, h = cv2.boundingRect(best)
    return x / W, y / H, (x + w) / W, (y + h) / H


def box_to_cols(box):
    cols = [False] * NUM_COLUMNS          # True = dim this column
    if box and MIRROR:
        box = (1 - box[2], box[1], 1 - box[0], box[3])
    if box:
        a = max(0, min(NUM_COLUMNS - 1, int(box[0] * NUM_COLUMNS)))
        b = max(0, min(NUM_COLUMNS - 1, int(box[2] * NUM_COLUMNS)))
        for c in range(a, b + 1):
            cols[c] = True
    return cols


def serial_reader(ser):
    global last_rx
    while True:
        try:
            line = ser.readline().decode(errors="ignore").strip()
            if line.startswith("{"):
                with lock:
                    state["esp"] = json.loads(line)
                last_rx = time.time()
        except Exception:
            time.sleep(0.05)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        global car_on, roof_bright, blip_delta
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n).decode(errors="ignore").strip()
        if self.path == "/mask" and len(body) == NUM_COLUMNS and set(body) <= {"0", "1"}:
            manual["mask"], manual["at"] = body, time.time()
        if self.path == "/cmd" and body in ("ON", "OFF"):
            car_on = body == "ON"
        elif self.path == "/cmd" and len(body) > 1 and body[0] in "BT" and body[1:].isdigit():
            if body[0] == "B":
                roof_bright = min(100, int(body[1:]))
            else:
                blip_delta = min(20000, int(body[1:]))
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.path == "/data":
            with lock:
                body = json.dumps(state).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/video":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    if latest_jpg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(latest_jpg)).encode() + b"\r\n\r\n" + latest_jpg + b"\r\n")
                    time.sleep(0.04)
            except Exception:
                pass
        else:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DASHBOARD)
            with open(path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)


def main():
    global latest_jpg
    locator = None
    if TRACK_MODE == "image":
        tpl = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
        if tpl is None:
            print("Could not read " + TEMPLATE_PATH + ". Put the toy car image next to this script.")
            return
        locator = CarLocator(tpl)

    ser = None
    if USE_SERIAL:
        ser = serial.Serial()
        ser.port, ser.baudrate, ser.timeout = SERIAL_PORT, BAUD_RATE, 1
        ser.dtr = False        # stop the ESP32 resetting when the port opens
        ser.rts = False
        ser.open()
        threading.Thread(target=serial_reader, args=(ser,), daemon=True).start()

    srv = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print("Dashboard: http://localhost:%d" % HTTP_PORT)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open camera")
        return

    if EXPOSURE is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
    ignore, calib_acc = None, None
    calib_until = time.time() + CALIB_SECONDS if locator is None else 0.0
    last_box, lost, last_msg, last_sent, last_diag = None, 0, "", 0.0, 0.0
    last_center, last_seen_at, was_seen, lost_at = None, 0.0, False, 0.0
    blink_at, last_on = None, True
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            now = time.time()
            near = last_center if (last_center and now - last_seen_at < 1.5) else None
            calibrating = locator is None and now < calib_until
            if calibrating:
                m = bright_mask(gray, BRIGHT_THRESHOLD - 40)      # lower threshold: catch lamp glow too
                calib_acc = m if calib_acc is None else cv2.bitwise_or(calib_acc, m)
                raw = None
            else:
                if calib_acc is not None:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (IGNORE_GROW, IGNORE_GROW))
                    ignore, calib_acc = cv2.dilate(calib_acc, k), None
                raw = locator.locate(gray) if locator else locate_bright(gray, near, ignore)
            if raw:
                c = ((raw[0] + raw[2]) / 2, (raw[1] + raw[3]) / 2)
                if not was_seen and last_center and BLINK_MIN_OFF <= now - lost_at <= BLINK_MAX_OFF \
                        and np.hypot(c[0] - last_center[0], c[1] - last_center[1]) < 0.2:
                    blink_at = now            # light vanished briefly and came back in the same place = blink
                last_center, last_seen_at, was_seen = c, now, True
            elif was_seen:
                was_seen, lost_at = False, now
            box = raw
            if box:
                last_box, lost = box, 0
            elif last_box and lost < HOLD_FRAMES:
                lost += 1
                box = last_box
            else:
                last_box = None

            cols = box_to_cols(box)
            msg = "".join("0" if c else "1" for c in cols)
            yc = (box[1] + box[3]) / 2 if box else 1.0
            depth = int(100 * min(1.0, max(0.0, (yc - 0.3) / 0.4)))   # 0 = far (top of frame), 100 = near (bottom)
            if manual["mask"] and time.time() - manual["at"] < 1.0:
                msg = manual["mask"]          # dashboard simulator mode drives the lights

            h, w = frame.shape[:2]
            if box:
                cv2.rectangle(frame, (int(box[0] * w), int(box[1] * h)),
                              (int(box[2] * w), int(box[3] * h)), (46, 176, 255), 2)
            if calibrating:
                cv2.putText(frame, "Learning room lights - phone flash OFF", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif ignore is not None:
                cv2.putText(frame, "c = relearn room lights", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with lock:
                state["tracking"] = box is not None
                state["box"] = list(box) if box else None
                state["cols"] = cols
                state["mask"] = msg
                state["depth"] = depth
                state["serial"] = {"open": ser is not None,
                                   "rx_age": (time.time() - last_rx) if last_rx else None}
            if ok:
                latest_jpg = jpg.tobytes()

            on = car_on
            if blink_at is not None:
                step = int((now - blink_at) / BLINK_STEP)
                if step < 2 * BLINK_COUNT:
                    on = car_on and step % 2 == 1      # off, on, off, on ...
                else:
                    blink_at = None

            if ser and (msg != last_msg or on != last_on or time.time() - last_sent > 0.2):
                last_on = on
                ser.write((("ON" if on else "OFF") + "\nB%d\nT%d\nD%d\n" % (roof_bright, blip_delta, depth) + msg + "\n").encode())
                last_msg, last_sent = msg, time.time()

            if ser and time.time() - last_diag > 3:
                last_diag = time.time()
                print("ESP32 status: " + ("OK" if last_rx and time.time() - last_rx < 2 else
                      "NOT RECEIVED - check COM port and flash the updated sketch"))
            cv2.imshow("Car tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and locator is None:
                calib_until, calib_acc, ignore = time.time() + CALIB_SECONDS, None, None
                was_seen, last_center = False, None
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if ser:
            ser.write(("1" * NUM_COLUMNS + "\n").encode())
            ser.close()


if __name__ == "__main__":
    main()