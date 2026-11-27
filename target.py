import cv2          # magic eye tool. let rock computer see
import time         # sun clock. tell when thing happen
import os           # look for file in cave
import numpy as np  # big counting stick. do math good

# ===== numbers you can change =====
BALL_D = 0.067      # how fat ball is (meter). this tennis ball
F = 600             # eye power (pixel). you must measure, or distance wrong
CAM_H = 0.8         # how high eye sit above ground (meter). go measure!
RIM = 0.5           # pretend catch height (meter). no trashcan yet, only pretend
g = 9.81            # sky pull. make all thing fall
LOW, HIGH = (25, 150, 80), (45, 255, 255)   # ball color range (HSV). yellow-green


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

    # put time in line. get landing spot (forward, left)
    return np.array([x0 + vx*T, y0 + vy*T]), rms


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
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
if not cap.isOpened():       # eye no open? ug quit
    raise SystemExit("Could not open the camera")

# ug memory
ts, pts, guesses = [], [], []   # times, ball spots, old guesses
prev = None                     # last time and spot ug see ball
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


# ===== motion eye =====
MIN_AREA = 300      # smaller moving blob is junk (pixel). raise if too many box
MAX_PART = 0.25     # blob bigger than this part of picture is body or light. skip

def new_memory():
    # eye learn what still cave look like. keep camera still!
    return cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40,
                                              detectShadows=True)

back = new_memory()

def find_motion(picture):
    soft = cv2.GaussianBlur(picture, (5, 5), 0)   # blur camera noise
    m = back.apply(soft)                          # white = changed
    m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]   # throw away shadow
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    found, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = picture.shape[0]*picture.shape[1]*MAX_PART
    return [cv2.boundingRect(c) for c in found
            if MIN_AREA < cv2.contourArea(c) < big], m


# ===== loop forever. one picture each time =====
while True:
    ok, frame = cap.read()       # grab picture
    if not ok:                   # no picture? stop
        break
    now = time.monotonic()       # remember when
    h, w = frame.shape[:2]       # picture tall and wide
    det = None                   # no ball found yet
    moving, motion_mask = find_motion(frame)   # look before ug draw on picture

    # turn picture to HSV color. keep only ball color (white), rest black
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOW, HIGH)
    # scrub away tiny white specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # fill small holes in blob
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # find outline of white blobs
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # keep only round blob. blob must fill half of its circle
    cs = [c for c in cs
          if cv2.contourArea(c) > 0.5*np.pi*cv2.minEnclosingCircle(c)[1]**2]

    # throw away tiny blob
    cs = [c for c in cs if cv2.minEnclosingCircle(c)[1] > 8]

    # remember biggest blobs, for saving pictures
    biggest = sorted(cs, key=cv2.contourArea, reverse=True)[:3]

    # how far blob from last ball spot (pixel)
    def gap(c):
        (x, y), _ = cv2.minEnclosingCircle(c)
        return np.hypot(x - last[1], y - last[2])

    # saw ball short time ago? only trust blob near there
    recent = last is not None and now - last[0] < 0.5
    if recent:
        cs = [c for c in cs if gap(c) < 200]

    # how good blob is: big AND near last spot
    def score(c):
        return cv2.contourArea(c) / (1 + (gap(c)/50 if recent else 0))

    if model is not None and cs:
        if not recent:
            # ug lost ball. ask brain: which of 3 best blob is ball?
            top = sorted(cs, key=score, reverse=True)[:3]
            cs = [c for c in top if is_ball(frame, c)]
            if cs:
                checked = now
        elif not ts and now - checked > 1.0:
            # following ball. ask brain again each second (not during throw)
            checked = now
            if not is_ball(frame, max(cs, key=score)):
                cs, last = [], None   # wrong thing! look again

    # press s: save blob pictures, before ug draw on them
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        os.makedirs(os.path.join(HERE, "crops"), exist_ok=True)
        for i, c in enumerate(biggest):
            name = f"{time.time_ns()}_{i}.jpg"
            cv2.imwrite(os.path.join(HERE, "crops", name), crop(frame, c))
        print("saved", len(biggest), "pictures")

    # yellow box = something move
    for mx, my, mw, mh in moving:
        cv2.rectangle(frame, (mx, my), (mx+mw, my+mh), (0, 255, 255), 1)

    if cs:   # ug see blob!
        # pick blob that big AND near last spot. u = across, v = down, r = size
        best = max(cs, key=score)
        (u, v), r = cv2.minEnclosingCircle(best)
        last = (now, u, v)   # remember spot
        if r > 8:   # tiny blob is junk. ignore
            # ball look small = far. ball look big = close
            d = F * BALL_D / (2*r)
            # turn picture spot into real world spot (forward, left, up)
            p = np.array([d, -(u - w/2)*d/F, CAM_H - (v - h/2)*d/F])
            det = (u, v, r, p)

            # ball move faster than 1.5 meter per second? then maybe throw
            fast = prev is not None and np.linalg.norm(p - prev[1]) / (now - prev[0]) > 1.5

            # ball just fall past catch height? (was above, now below)
            if fast and guesses and prev[1][2] > RIM >= p[2]:
                # find exact spot between last dot and this dot
                a = (prev[1][2] - RIM) / (prev[1][2] - p[2])
                actual = (prev[1] + a*(p - prev[1]))[:2]
                # how wrong was ug? check first guess and last guess
                first_err = np.linalg.norm(guesses[0] - actual)
                last_err = np.linalg.norm(guesses[-1] - actual)
                ts, pts, guesses = [], [], []   # throw done. forget dots

            # ball fast and still high? save dot
            elif fast and p[2] > RIM:
                if not ts:   # new throw. wipe old answers
                    pred = rms = actual = first_err = last_err = None
                ts.append(now)
                pts.append(p)
                if len(ts) >= 5:   # need 5 dots before ug guess
                    # time start from zero
                    pred, rms = predict(np.array(ts) - ts[0], np.array(pts))
                    if pred is not None:
                        guesses.append(pred)   # remember guess

            # ball slow or low? not throw. forget dots
            else:
                ts, pts, guesses = [], [], []

            prev = (now, p)   # remember for next picture
            # draw red box around ball, with name on top
            top_left = (int(u - r), int(v - r))
            bottom_right = (int(u + r), int(v + r))
            cv2.rectangle(frame, top_left, bottom_right, (0, 0, 255), 2)
            cv2.putText(frame, "ball", (int(u - r), max(int(v - r) - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # no new dot for 0.2 second? ball gone. forget throw
    if ts and now - ts[-1] > 0.2:
        ts, pts, guesses = [], [], []

    # ===== words for side panel =====
    lines = ["DETECTION",
             f"found: {'yes' if det else 'no'}",
             f"pixel: {fmt(det[:2]) if det else '--'}",
             f"radius: {f'{det[2]:.1f} px' if det else '--'}",
             f"xyz (m): {fmt(det[3]) if det else '--'}",
             f"throw points: {len(pts)}",
             f"moving things: {len(moving)}",
             "",
             "PREDICTION",
             f"landing: {fmt(pred)}",
             f"actual: {fmt(actual)}",
             "",
             "ERROR",
             f"fit RMS: {cm(rms)}",
             f"first guess: {cm(first_err)}",
             f"last guess: {cm(last_err)}"]

    panel = np.zeros((h, 320, 3), np.uint8)   # make black wall
    for i, text in enumerate(lines):          # paint words, one under other
        cv2.putText(panel, text, (10, 25 + 24*i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1)

    # glue picture and wall side by side. show to human
    cv2.imshow("track", np.hstack([frame, panel]))
    cv2.imshow("mask", mask)   # white = what eye think is ball
    cv2.imshow("motion mask", motion_mask)   # white = what move
    if key == ord("r"):                      # press r = relearn background
        back = new_memory()
    if key == ord("q"):   # press q = go sleep
        break

# ===== clean cave =====
cap.release()             # close eye
cv2.destroyAllWindows()   # close window
