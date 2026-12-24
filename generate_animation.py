"""Genere une animation MP4 de 10 s : un chat descend un escalier.

Usage :
    python3 generate_animation.py --samples   # images cles dans /tmp/cat_samples
    python3 generate_animation.py --video     # chat_escalier.mp4 (1280x720, 30 fps)
"""

import math
import sys
from math import atan2, acos, cos, sin, pi, sqrt, floor

import numpy as np
from PIL import Image, ImageDraw

W, H = 1280, 720
S = 2  # sur-echantillonnage anti-alias
FPS = 30
DURATION = 10.0

FUR = (232, 145, 58)
FUR_DARK = (196, 122, 43)
FUR_FAR = (200, 126, 51)
STRIPE = (192, 106, 27)
BELLY = (246, 215, 174)
CREAM = (248, 226, 192)
NOSE = (217, 122, 122)
EAR_IN = (233, 170, 150)
EYE = (127, 176, 105)
TAIL_TIP = (160, 90, 30)
WHISKER = (245, 240, 230)

# Profil de l'escalier : (x_debut, y_surface)
STEP_X = [340, 480, 620, 760, 900, 1040]
STEP_Y = [290, 352, 414, 476, 538, 600, 662]


def ground_y(x):
    if x < STEP_X[0]:
        return STEP_Y[0]
    for i in range(1, len(STEP_X)):
        if x < STEP_X[i]:
            return STEP_Y[i]
    return STEP_Y[-1]


V = 105.0
X0 = 150.0


def root_x(t):
    if t < 0.5:
        return X0 + V * t * t
    if t <= 9.0:
        return X0 + V * 0.25 + V * (t - 0.5)
    x1 = X0 + V * 0.25 + V * 8.5
    tau = t - 9.0
    return x1 + V * (tau - tau * tau / 2)


def root_ground(t):
    vals = [ground_y(root_x(t + d)) for d in (-0.18, -0.09, 0.0, 0.09, 0.18)]
    return sum(vals) / len(vals)


ROOT_H = 56.0
T_GAIT = 0.5
DUTY = 0.45
L1 = L2 = 40.0


def root_y(t):
    bob = 1.5 * sin(2 * pi * t / 0.25)
    return root_ground(t) - ROOT_H + bob


def root_angle(t):
    dt = 0.08
    vy = root_y(t + dt) - root_y(t - dt)
    vx = root_x(t + dt) - root_x(t - dt)
    a = atan2(vy, vx) * 0.6
    return max(-0.35, min(0.35, a))


def rot(px, py, cx, cy, ang):
    ca, sa = cos(ang), sin(ang)
    dx, dy = px - cx, py - cy
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def off(root, dx, dy, ang):
    ca, sa = cos(ang), sin(ang)
    return (root[0] + dx * ca - dy * sa, root[1] + dx * sa + dy * ca)


# pattes : (offset_x par rapport a la racine, phase, avant ?)
LEGS = {
    "HN": (-56, 0.00, False),
    "FN": (56, 0.25, True),
    "HF": (-56, 0.50, False),
    "FF": (56, 0.75, True),
}


def home_pos(name, t):
    ox = LEGS[name][0]
    hx = root_x(t) + ox
    return (hx, ground_y(hx))


def foot_pos(name, t):
    phase = LEGS[name][1]
    n = floor(t / T_GAIT + phase)
    tau = (t / T_GAIT + phase) - n
    t_land = (n - phase) * T_GAIT + DUTY * T_GAIT
    B = home_pos(name, t_land)
    A = home_pos(name, t_land - T_GAIT)
    if tau < DUTY:
        u = tau / DUTY
        x = A[0] + (B[0] - A[0]) * u
        y = A[1] + (B[1] - A[1]) * u - 16 * sin(pi * u)
        return (x, y)
    return B


def ik(ax, ay, fx, fy, bend):
    dx, dy = fx - ax, fy - ay
    dist = sqrt(dx * dx + dy * dy)
    maxd = L1 + L2 - 1.0
    clamped = False
    if dist > maxd:
        dist = maxd
        clamped = True
    dist = max(dist, 8.0)
    if clamped and sqrt(dx * dx + dy * dy) > 0:
        fx = ax + dx / sqrt(dx * dx + dy * dy) * dist
        fy = ay + dy / sqrt(dx * dx + dy * dy) * dist
    base = atan2(fy - ay, fx - ax)
    cosA = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist)
    cosA = max(-1.0, min(1.0, cosA))
    A = acos(cosA)
    ka = base + bend * A
    kx = ax + L1 * cos(ka)
    ky = ay + L1 * sin(ka)
    return (kx, ky), (fx, fy)


# ---------- primitives de dessin (coordonnees logiques, echelle S) ----------

def P(p):
    return (p[0] * S, p[1] * S)


def poly(d, pts, fill):
    d.polygon([P(p) for p in pts], fill=fill)


def ell(d, cx, cy, rx, ry, fill, ang=0.0):
    pts = []
    for i in range(48):
        a = 2 * pi * i / 48
        x, y = rx * cos(a), ry * sin(a)
        pts.append(rot(cx + x, cy + y, cx, cy, ang))
    poly(d, pts, fill)


def rect(d, x0, y0, x1, y1, fill):
    d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=fill)


def thick(d, pts, fill, w):
    d.line([P(p) for p in pts], fill=fill, width=max(1, int(w * S)), joint="curve")
    r = w / 2
    for p in (pts[0], pts[-1]):
        ell(d, p[0], p[1], r, r, fill)


def bezier(p0, p1, p2, n=24):
    pts = []
    for i in range(n + 1):
        u = i / n
        x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0]
        y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]
        pts.append((x, y))
    return pts


# ---------- decor (image de base statique) ----------

def make_base():
    img = Image.new("RGB", (W * S, H * S))
    d = ImageDraw.Draw(img)
    top = (245, 237, 223)
    bottom = (231, 215, 192)
    for y in range(H * S):
        u = y / (H * S - 1)
        c = tuple(int(top[i] + (bottom[i] - top[i]) * u) for i in range(3))
        d.line([(0, y), (W * S, y)], fill=c)
    # massif de l'escalier : profil en escalier
    profile = [(0, STEP_Y[0])]
    x = STEP_X[0]
    profile.append((x, STEP_Y[0]))
    for i in range(1, len(STEP_Y)):
        profile.append((x, STEP_Y[i]))
        if i < len(STEP_Y) - 1:
            x = STEP_X[i]
            profile.append((x, STEP_Y[i]))
    profile.append((W, STEP_Y[-1]))
    profile += [(W, H), (0, H)]
    poly(d, profile, (201, 180, 147))
    # bandes des marches (dessus clair) et contremarches (sombre)
    for i in range(len(STEP_Y)):
        x0 = 0 if i == 0 else STEP_X[i - 1]
        x1 = STEP_X[i] if i < len(STEP_X) else W
        y = STEP_Y[i]
        d.rectangle([x0 * S, y * S, x1 * S, (y + 7) * S], fill=(230, 215, 186))
        if i > 0:
            d.rectangle([(x0 - 5) * S, STEP_Y[i - 1] * S, (x0 + 5) * S, y * S], fill=(168, 143, 108))
    # liseré du profil
    line_pts = [(0, STEP_Y[0]), (STEP_X[0], STEP_Y[0])]
    x = STEP_X[0]
    for i in range(1, len(STEP_Y)):
        line_pts.append((x, STEP_Y[i]))
        if i < len(STEP_Y) - 1:
            x = STEP_X[i]
            line_pts.append((x, STEP_Y[i]))
    line_pts.append((W, STEP_Y[-1]))
    d.line([P(p) for p in line_pts], fill=(143, 119, 90), width=2 * S, joint="curve")
    return img


# ---------- chat ----------

def draw_leg(d, name, t, root, ang, far=False):
    ox, _, front = LEGS[name]
    fx, fy = foot_pos(name, t)
    if far:
        fx -= 6
        fy -= 3
    anchor_off = (46 if front else -46, -6 if front else 0)
    ax, ay = off(root, anchor_off[0] - (8 if far else 0), anchor_off[1] - (6 if far else 0), ang)
    bend = 1 if front else -1
    (kx, ky), (fx, fy) = ik(ax, ay, fx, fy, bend)
    color = FUR_FAR if far else FUR
    thick(d, [(ax, ay), (kx, ky), (fx, fy)], color, 12 if not far else 11)
    ell(d, fx + 3, fy - 2, 10, 5, color, ang=0)


def draw_tail(d, t, root, ang):
    desc = max(0.0, min(1.0, (root_ground(t) - STEP_Y[0]) / (STEP_Y[-1] - STEP_Y[0])))
    base = off(root, -58, -16, ang)
    sway = sin(2 * pi * t / 1.6) * 12
    p1 = (base[0] - 35, base[1] - 30 + sway * 0.5)
    p2 = (base[0] - 72, base[1] - 26 + sway * 0.4 + 20 * desc)
    pts = bezier(base, p1, p2, 24)
    n = len(pts) - 1
    for i in range(n):
        u = i / (n - 1)
        w = 11 - 6 * u
        color = TAIL_TIP if u > 0.78 else (STRIPE if 0.45 < u < 0.55 or 0.62 < u < 0.70 else FUR)
        thick(d, [pts[i], pts[i + 1]], color, w)


def draw_body(d, t, root, ang):
    ell(d, root[0], root[1], 64, 33, FUR, ang)
    chest = off(root, 38, -2, ang)
    ell(d, chest[0], chest[1], 30, 31, FUR, ang)
    haunch = off(root, -42, 0, ang)
    ell(d, haunch[0], haunch[1], 33, 34, FUR, ang)
    belly_c = off(root, 0, 18, ang)
    ell(d, belly_c[0], belly_c[1], 42, 11, (240, 205, 160), ang)
    # rayures du dos
    for dx in (-32, -14, 4, 22):
        ry_top = -33 * sqrt(max(0.0, 1 - (dx / 64) ** 2))
        p0 = off(root, dx, ry_top + 3, ang)
        p1 = off(root, dx + 4, ry_top + 20, ang)
        thick(d, [p0, p1], STRIPE, 5)


def blink_open(t):
    for bt in (4.2, 8.4):
        dt = abs(t - bt)
        if dt < 0.09:
            return 0.15 + 0.85 * (dt / 0.09)
    return 1.0


def draw_head(d, t, root, ang):
    desc = max(0.0, min(1.0, (root_ground(t) - STEP_Y[0]) / (STEP_Y[-1] - STEP_Y[0])))
    hc_ang = ang * 0.7 + 0.12 * desc
    hc = off(root, 66, -30, ang * 0.7)

    def tr(p):
        return rot(hc[0] + p[0], hc[1] + p[1], hc[0], hc[1], hc_ang)

    def tell(p):
        return tr(p)

    # oreille lointaine
    poly(d, [tell((-20, -18)), tell((-14, -40)), tell((-2, -22))], FUR_DARK)
    # tete
    pts = []
    for i in range(48):
        a = 2 * pi * i / 48
        pts.append(tell((28 * cos(a), 26 * sin(a))))
    poly(d, pts, FUR)
    # oreille proche
    poly(d, [tell((2, -22)), tell((14, -44)), tell((24, -16))], FUR)
    poly(d, [tell((8, -22)), tell((14, -36)), tell((19, -19))], EAR_IN)
    # rayures du front
    for x0 in (-8, 0, 8):
        thick(d, [tell((x0, -22)), tell((x0 + 1, -13))], STRIPE, 3)
    # museau
    m = tell((18, 8))
    ell(d, m[0], m[1], 12, 9, CREAM, hc_ang)
    ch = tell((12, 16))
    ell(d, ch[0], ch[1], 8, 6, CREAM, hc_ang)
    # nez
    poly(d, [tell((25, 2)), tell((32, 2)), tell((28.5, 7))], NOSE)
    # bouche
    thick(d, [tell((28.5, 7)), tell((27, 12))], (150, 110, 80), 1.5)
    # oeil
    op = blink_open(t)
    e = tell((11, -6))
    if op > 0.3:
        ell(d, e[0], e[1], 5, 6 * op, EYE, hc_ang)
        pu = tell((12, -6))
        ell(d, pu[0], pu[1], 2, 4.5 * op, (20, 20, 20), hc_ang)
        gl = tell((9.5, -9))
        ell(d, gl[0], gl[1], 1.4, 1.4, (255, 255, 255), hc_ang)
    else:
        thick(d, [tell((6, -6)), tell((16, -6))], (60, 40, 20), 2)
    # moustaches
    for dy, dx in ((-2, 20), (3, 22), (8, 20)):
        thick(d, [tell((24, 6 + dy * 0.3)), tell((24 + dx, 6 + dy))], WHISKER, 1)


def render_frame(base, t):
    img = base.copy()
    # ombre portee
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    sx = root_x(t) + 10
    sy = ground_y(root_x(t)) + 3
    od.ellipse([(sx - 75) * S, (sy - 9) * S, (sx + 75) * S, (sy + 9) * S], fill=(60, 45, 30, 70))
    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    d = ImageDraw.Draw(img)
    root = (root_x(t), root_y(t))
    ang = root_angle(t)
    draw_tail(d, t, root, ang)
    draw_leg(d, "FF", t, root, ang, far=True)
    draw_leg(d, "HF", t, root, ang, far=True)
    draw_body(d, t, root, ang)
    draw_leg(d, "HN", t, root, ang)
    draw_leg(d, "FN", t, root, ang)
    draw_head(d, t, root, ang)
    img = img.convert("RGB").resize((W, H), Image.LANCZOS)
    return img


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--samples"
    base = make_base()
    if mode == "--samples":
        import os
        os.makedirs("/tmp/cat_samples", exist_ok=True)
        for t in (0.3, 2.2, 3.4, 5.0, 6.1, 8.0, 9.7):
            img = render_frame(base, t)
            img.save(f"/tmp/cat_samples/frame_{t:04.1f}.png")
            print("sample", t)
    else:
        import imageio_ffmpeg
        out = "chat_escalier.mp4"
        w = imageio_ffmpeg.write_frames(
            out, (W, H), fps=FPS, codec="libx264",
            output_params=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        w.send(None)
        n = int(FPS * DURATION)
        for i in range(n):
            t = i / FPS
            frame = render_frame(base, t)
            w.send(np.asarray(frame, dtype=np.uint8).tobytes())
            if i % 30 == 0:
                print(f"frame {i}/{n}", flush=True)
        w.close()
        print("video écrite :", out)


if __name__ == "__main__":
    main()
