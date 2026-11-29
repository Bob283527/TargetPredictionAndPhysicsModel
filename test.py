import cv2          # magic eye tool. let rock computer see
import time         # sun clock. tell when thing happen
import os           # look for file in cave
import csv          # write number table
import numpy as np  # big counting stick. do math good

# ===== numbers you can change =====
CAMERA = 1          # which eye. 0 = laptop, 1 or 2 = new camera
BALL_D = 0.067      # how fat ball is (meter). this tennis ball
F = 507             # eye power (pixel). NEW CAMERA: measure again! F = radius at 1 m x 29.85
CAM_H = 1.03         # how high eye sit above ground (meter). go measure!
RIM = 0.9           # pretend catch height (meter). no trashcan yet, only pretend
g = 9.81            # sky pull. make all thing fall
LOW, HIGH = (25, 150, 80), (45, 255, 255)   # ball color range (HSV). yellow-green
MIN_PIX_SPEED = 250  # ball must cross picture this fast (pixel per second) = throw
USE_KALMAN = False  # True = smooth dots before guess. press k to switch


# ===== guess where ball go =====
def predict(t, p):
    # t = when ug see ball. p = where ug see ball
    # p column: 0 = forward, 1 = left, 2 = up

    # forward and left: ball go steady. draw straight line through dots
    vx, x0 = np.polyfit(t, p[:, 0], 1)   # vx = speed, x0 = start spot
    vy, y0 = np.polyfit(t, p[:, 1], 1)

    # up: sky pull bend path. ug add pull back, then path straight too
    zl = p[:, 2] + 0.5*g*t**2
    vz, z0 = np.polyfit(t, zl, 1)

    # how far dots wiggle from ug line. small = good. big = eye confused
    res = np.column_stack([p[:, 0] - (x0 + vx*t),
                           p[:, 1] - (y0 + vy*t),
                           zl - (z0 + vz*t)])
    rms = np.sqrt(np.mean(np.sum(res**2, axis=1)))   # average wiggle

    # solve: when ball reach catch height?
    disc = vz**2 + 2*g*(z0 - RIM)
    if disc < 0:                  # ball never go that high. no answer
        return None, rms
    T = (vz + np.sqrt(disc)) / g  # pick later time. that when ball fall down
    if not np.isfinite(T) or T <= 0:   # silly time? no answer
        return None, rms

    # put time in line. get landing spot (forward, left)
    return np.array([x0 + vx*T, y0 + vy*T]), rms


# ===== smoother (Kalman filter). only used during throw =====
class Smoother:
    def __init__(self, t, p):
        self.t = t
        self.x = np.r_[p, 0.0, 0.0, 0.0]                 # spot, then speed
        self.P = np.diag([0.01, 0.01, 0.01, 25, 25, 25])  # ug not know speed yet
        self.R = np.diag([0.10, 0.02, 0.02])**2          # forward most wiggly

    def update(self, t, p):
        dt = t - self.t
        self.t = t
        A = np.eye(6)
        A[:3, 3:] = dt*np.eye(3)
        # guess where ball go, sky pull included
        self.x = A @ self.x
        self.x[2] -= 0.5*g*dt**2
        self.x[5] -= g*dt
        # small push from air and surprise
        G = np.vstack([0.5*dt**2*np.eye(3), dt*np.eye(3)])
        self.P = A @ self.P @ A.T + G @ G.T
        # mix guess with what eye see
        K = self.P[:, :3] @ np.linalg.inv(self.P[:3, :3] + self.R)
        self.x = self.x + K @ (p - self.x[:3])
        self.P = self.P - K @ self.P[:3, :]
        return self.x[:3].copy()


# ===== grow patchy ball =====
def grow(hsv, strict):
    # loose color: same hue, but allow pale and dark part of ball
    low = (LOW[0], int(LOW[1]*0.6), int(LOW[2]*0.6))
    loose = cv2.inRange(hsv, low, HIGH)
    count, label = cv2.connectedComponents(loose)
    out = strict.copy()
    for i in np.unique(label[(strict > 0) & (label > 0)]):
        part = label == i
        seed = np.count_nonzero(strict[part])
        if np.count_nonzero(part) > 3*seed:   # grow too much = leak to wall
            continue
        blob = part.astype(np.uint8)*255
        cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        r = cv2.minEnclosingCircle(c)[1]
        if cv2.contourArea(c) > 0.6*np.pi*r*r:   # still round? keep
            out[part] = 255
    return out


# ===== flying ball look like pale streak. find by move AND color =====
def find_streak(hsv, motion):
    if not picked and LOW == (0, 0, 0):
        return []
    low = (max(LOW[0]-5, 0), int(LOW[1]*0.5), int(LOW[2]*0.5))
    high = (min(HIGH[0]+5, 179), 255, 255)
    both = cv2.inRange(hsv, low, high) & motion      # right color AND moving
    both = cv2.morphologyEx(both, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(both, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in cs:
        (x, y), (a, b), _ = cv2.minAreaRect(c)
        short, long = min(a, b), max(a, b)
        area = cv2.contourArea(c)
        # not tiny, not too long, mostly filled
        if short >= 14 and long <= 5*short and area >= 0.55*a*b:
            found.append((area, x, y, short/2))      # width of streak = ball width
    return found


# ===== make number pretty for screen =====
def fmt(a):
    # no number? show --
    return "--" if a is None else ", ".join(f"{x:.2f}" for x in a)

def cm(a):
    # turn meter into centimeter
    return "--" if a is None else f"{a*100:.1f} cm"


# ===== smart brain from Teachable Machine =====
HERE = os.path.dirname(os.path.abspath(__file__))   # folder where code live
MODEL_FILE = os.path.join(HERE, "keras_model.h5")
LABEL_FILE = os.path.join(HERE, "labels.txt")
SURE = 0.8      # how sure brain must be (0 to 1). say "ball" only if this sure
model = None    # no brain yet

if os.path.exists(MODEL_FILE):
    import tf_keras

    # old brain file have extra word "groups". ug throw it away
    class FixLayer(tf_keras.layers.DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    model = tf_keras.models.load_model(
        MODEL_FILE, compile=False,
        custom_objects={"DepthwiseConv2D": FixLayer})
    # each line look like "0 ball". keep only name
    with open(LABEL_FILE) as f:
        names = [line.split(maxsplit=1)[1].strip().lower()
                 for line in f if line.strip()]
    if "ball" not in names:
        raise SystemExit("Name one Teachable Machine class: ball")
    BALL_ID = names.index("ball")
    print("brain loaded")
else:
    print("no keras_model.h5. color only. press s to save training pictures")

def crop(picture, blob):
    # cut square around blob, little bit bigger than blob
    (x, y), r = cv2.minEnclosingCircle(blob)
    half = int(r*1.4)
    x, y = int(x), int(y)
    piece = picture[max(y-half, 0):y+half, max(x-half, 0):x+half]
    return cv2.resize(piece, (224, 224))   # brain want 224 x 224

def is_ball(picture, blob):
    # brain want RGB color, numbers from -1 to 1
    img = cv2.cvtColor(crop(picture, blob), cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32)[None] / 127.5 - 1
    score = np.asarray(model(x, training=False))[0][BALL_ID]
    return score >= SURE


# ===== wake up eye =====
# 0 = first camera ug find. Windows (nt) use DSHOW way, more happy
cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
# ask new eye for big fast picture
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 120)
# eye tell what it really give
print("camera:", cap.get(cv2.CAP_PROP_FRAME_WIDTH), "x",
      cap.get(cv2.CAP_PROP_FRAME_HEIGHT), "fps", cap.get(cv2.CAP_PROP_FPS))
if not cap.isOpened():       # eye no open? ug quit
    raise SystemExit("Could not open the camera")

# ug memory
ts, pts, guesses = [], [], []   # times, ball spots, old guesses
prev = None                     # last time and spot ug see ball
prev_px = None                  # last spot in picture (across, down)
locked = False                  # camera light and color locked?
pred = rms = actual = first_err = last_err = None   # answers. empty for now

# ===== ug click ball, eye learn ball color =====
hsv = None   # color picture. empty for now

def pick(event, x, y, flags, param):
    global LOW, HIGH, picked, last, checked
    # right click = ug forget color, start over
    if event == cv2.EVENT_RBUTTONDOWN:
        picked, last = False, None
        LOW, HIGH = (0, 0, 0), (0, 0, 0)
        print("color forgot. left click ball")
        return
    # only left click on camera picture count
    if event != cv2.EVENT_LBUTTONDOWN or hsv is None:
        return
    if x >= hsv.shape[1] or y >= hsv.shape[0]:
        return
    # grab small patch where ug click. take middle color
    patch = hsv[max(y-3, 0):y+4, max(x-3, 0):x+4].reshape(-1, 3)
    hue, sat, val = (int(n) for n in np.median(patch, axis=0))
    low = (max(hue-8, 0), max(sat-60, 80), max(val-70, 40))
    high = (min(hue+8, 179), 255, 255)
    # click again = add more shade. range grow bigger
    if picked:
        low = tuple(min(i, j) for i, j in zip(low, LOW))
        high = tuple(max(i, j) for i, j in zip(high, HIGH))
    LOW, HIGH, picked = low, high, True
    last = (time.monotonic(), x, y)   # ball is here. look here
    checked = last[0]                 # human say ball. trust human
    print("new color", LOW, HIGH)

picked = False   # ug not click yet
checked = 0      # when brain last check ball
last = None      # when and where ug last see ball (time, across, down)
cv2.namedWindow("track")               # make window
cv2.setMouseCallback("track", pick)    # window tell ug about click


# ===== write each throw in table =====
LOG_FILE = os.path.join(HERE, "prediction_log.csv")
fit_pts = []       # dots ug use for guess (raw or smooth)
smoother = None
