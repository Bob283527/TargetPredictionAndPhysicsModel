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

