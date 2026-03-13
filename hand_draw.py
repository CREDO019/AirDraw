"""
╔══════════════════════════════════════════════════════════════╗
║          HAND DRAW PRO  –  v3.0  (Shape Intelligence)        ║
║  MediaPipe Hand Landmarker  |  OpenCV  |  Apple M4           ║
╚══════════════════════════════════════════════════════════════╝

GESTURE CONTROLS
  ☝  Index only       → Draw / Paint
  ✌  Index + Middle   → Move / Hover
  ✊  Fist (hold 0.6s) → UNDO

SHAPE RECOGNITION  (lift finger after drawing a closed shape)
  △  Triangle   →  perfect equilateral-ish triangle
  □  Square     →  perfect square
  ▭  Rectangle  →  perfect rectangle
  ○  Circle     →  perfect circle
  ✦  Line       →  straight line snap

KEYBOARD
  1–7   → Tool  (Brush / Neon / Spray / Rainbow / Eraser / Ink / Pixel)
  ← →   → Colour palette
  ↑ ↓   → Brush size
  C     → Clear canvas
  Z     → Undo
  S     → Save PNG → saved/
  Q     → Quit
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
from pathlib import Path
import os, time, threading, collections, math, random

BASE_DIR   = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
SAVE_DIR   = BASE_DIR / "saved"
SAVE_DIR.mkdir(exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(BASE_DIR / ".cache"))
(BASE_DIR / ".matplotlib").mkdir(exist_ok=True)
(BASE_DIR / ".cache" / "fontconfig").mkdir(parents=True, exist_ok=True)

# ── third-party ───────────────────────────────────────────────────────────────
import cv2
import mediapipe as mp
import numpy as np

BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode           = mp.tasks.vision.RunningMode
mpImage               = mp.Image
ImageFormat           = mp.ImageFormat
mp_draw               = mp.tasks.vision.drawing_utils
mp_conns              = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
W, H = 1280, 720

PALETTE = [
    ("Violet",  (230,  60, 255)),
    ("Cyan",    ( 30, 220, 255)),
    ("Lime",    ( 40, 255, 100)),
    ("Amber",   ( 20, 180, 255)),
    ("Rose",    ( 80,  80, 255)),
    ("Sky",     (255, 190,  60)),
    ("White",   (255, 255, 255)),
    ("Ice",     (220, 230, 255)),
]

TOOL_INFO = [
    ("Brush",   "1"),
    ("Neon",    "2"),
    ("Spray",   "3"),
    ("Rainbow", "4"),
    ("Eraser",  "5"),
    ("Ink",     "6"),
    ("Pixel",   "7"),
]

BRUSH_SIZES = [3, 6, 10, 16, 24, 36]

# HUD tokens (BGR)
_BG    = (10,  12,  22)
_PANEL = (22,  26,  46)
_ACC1  = (255,  80, 200)
_ACC2  = ( 60, 210, 255)
_ACC3  = ( 60, 230, 120)   # green accent for shape detect
_FG    = (220, 220, 240)
_DIM   = (110, 110, 140)

UNDO_DEPTH = 30
FIST_HOLD  = 0.55


# ═══════════════════════════════════════════════════════════════════════════════
#  THREADED CAMERA
# ═══════════════════════════════════════════════════════════════════════════════
class ThreadedCamera:
    def __init__(self, idx=0):
        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 60)
        self._cap  = cap
        self._frame= None
        self._lock = threading.Lock()
        self._run  = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._run:
            ok, f = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = f

    def read(self):
        with self._lock:
            return (True, self._frame.copy()) if self._frame is not None else (False, None)

    def release(self):
        self._run = False
        time.sleep(0.05)
        self._cap.release()


# ═══════════════════════════════════════════════════════════════════════════════
#  FPS COUNTER
# ═══════════════════════════════════════════════════════════════════════════════
class FPSCounter:
    def __init__(self, n=45):
        self._t = collections.deque(maxlen=n)

    def tick(self):
        self._t.append(time.perf_counter())

    @property
    def fps(self):
        if len(self._t) < 2: return 0.
        d = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / d if d else 0.


# ═══════════════════════════════════════════════════════════════════════════════
#  STROKE SMOOTHER
# ═══════════════════════════════════════════════════════════════════════════════
class Smoother:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self._x = self._y = None

    def update(self, x, y):
        if self._x is None:
            self._x, self._y = float(x), float(y)
        else:
            self._x = self.alpha * x + (1 - self.alpha) * self._x
            self._y = self.alpha * y + (1 - self.alpha) * self._y
        return int(self._x), int(self._y)

    def reset(self):
        self._x = self._y = None


# ═══════════════════════════════════════════════════════════════════════════════
#  CANVAS MANAGER  (undo stack)
# ═══════════════════════════════════════════════════════════════════════════════
class CanvasManager:
    def __init__(self):
        self._current = np.zeros((H, W, 3), np.uint8)
        self._history = collections.deque(maxlen=UNDO_DEPTH)

    @property
    def canvas(self):
        return self._current

    def snapshot(self):
        self._history.append(self._current.copy())

    def undo(self):
        if self._history:
            self._current = self._history.pop()

    def clear(self):
        self.snapshot()
        self._current[:] = 0

    def draw_callback(self):
        self.snapshot()


# ═══════════════════════════════════════════════════════════════════════════════
#  STROKE BUFFER  – collects points during a draw gesture
# ═══════════════════════════════════════════════════════════════════════════════
class StrokeBuffer:
    MIN_POINTS  = 25    # ignore micro-strokes
    MIN_LENGTH  = 60    # pixels of total arc length

    def __init__(self):
        self._pts: list[tuple[int,int]] = []

    def reset(self):
        self._pts = []

    def add(self, x, y):
        self._pts.append((x, y))

    @property
    def points(self):
        return self._pts

    def arc_length(self) -> float:
        total = 0.0
        for i in range(1, len(self._pts)):
            dx = self._pts[i][0] - self._pts[i-1][0]
            dy = self._pts[i][1] - self._pts[i-1][1]
            total += math.hypot(dx, dy)
        return total

    def is_closed(self, threshold=60) -> bool:
        if len(self._pts) < 2:
            return False
        d = math.hypot(self._pts[-1][0] - self._pts[0][0],
                       self._pts[-1][1] - self._pts[0][1])
        return d < threshold

    def is_valid(self) -> bool:
        return len(self._pts) >= self.MIN_POINTS and self.arc_length() >= self.MIN_LENGTH


# ═══════════════════════════════════════════════════════════════════════════════
#  SHAPE RECOGNIZER
class ShapeResult:
    def __init__(self, name: str, vertices=None,
                 center=None, radius=0, bbox=None):
        self.name    = name       # "triangle","square","rectangle","circle","line","none"
        self.verts   = vertices   # for polygon shapes
        self.center  = center     # for circle / center label
        self.radius  = radius     # for circle
        self.bbox    = bbox       # (x,y,w,h) bounding box


class ShapeRecognizer:
    """Classify a stroke buffer into a geometric shape using approxPolyDP."""

    # How tightly to snap (higher = more aggressive simplification)
    POLY_EPS_RATIO = 0.04

    @classmethod
    def recognize(cls, buf: StrokeBuffer) -> ShapeResult:
        if not buf.is_valid():
            return ShapeResult("none")

        pts = np.array(buf.points, dtype=np.int32)

        # ── Line (not closed) ──────────────────────────────────────────────
        if not buf.is_closed(threshold=70):
            return cls._try_line(pts)

        # ── Closed shape ───────────────────────────────────────────────────
        # Resample to reduce noise, then approxPolyDP
        hull   = cv2.convexHull(pts)
        peri   = cv2.arcLength(hull, True)
        eps    = cls.POLY_EPS_RATIO * peri
        approx = cv2.approxPolyDP(hull, eps, True)
        n      = len(approx)

        x, y, w, h = cv2.boundingRect(approx)
        cx, cy = x + w // 2, y + h // 2
        bbox   = (x, y, w, h)

        if n == 3:
            return ShapeResult("triangle", approx, (cx, cy), bbox=bbox)

        if n == 4:
            ar = w / h if h else 1
            name = "square" if 0.85 <= ar <= 1.15 else "rectangle"
            return ShapeResult(name, approx, (cx, cy), bbox=bbox)

        if n >= 5:
            # Circle check: compare contour area to bounding circle area
            _, rad = cv2.minEnclosingCircle(pts)
            rad   = int(rad)
            circle_area = math.pi * rad * rad
            cont_area   = cv2.contourArea(hull)
            ratio = cont_area / circle_area if circle_area else 0
            if ratio > 0.72:
                return ShapeResult("circle", None, (cx, cy), radius=rad, bbox=bbox)
            # Fallback: polygon with n vertices
            return ShapeResult(f"poly{n}", approx, (cx, cy), bbox=bbox)

        return ShapeResult("none")

    @staticmethod
    def _try_line(pts) -> ShapeResult:
        """Snap a stroke to a straight line if it's roughly collinear."""
        p1  = tuple(pts[0])
        p2  = tuple(pts[-1])
        mid = pts[len(pts)//2]

        # Distance of midpoint from the line p1→p2
        dx, dy = p2[0]-p1[0], p2[1]-p1[1]
        length = math.hypot(dx, dy)
        if length < 30:
            return ShapeResult("none")
        dist = abs(dy*mid[0] - dx*mid[1] + p2[0]*p1[1] - p2[1]*p1[0]) / length
        linearity = dist / length

        if linearity < 0.12:
            cx = (p1[0]+p2[0])//2
            cy = (p1[1]+p2[1])//2
            verts = np.array([[p1], [p2]], dtype=np.int32)
            return ShapeResult("line", verts, (cx, cy))

        return ShapeResult("none")


# ═══════════════════════════════════════════════════════════════════════════════
#  SHAPE RENDERER  – draw perfect clean shapes onto canvas
# ═══════════════════════════════════════════════════════════════════════════════
class ShapeRenderer:
    SHAPE_ICONS = {
        "triangle":  "△",
        "square":    "□",
        "rectangle": "▭",
        "circle":    "○",
        "line":      "╌",
    }

    @staticmethod
    def _neon_draw(canvas, draw_fn, color):
        """Draw shape with layered glow."""
        layers = [
            (canvas.copy(), 0.06, 14),
            (canvas.copy(), 0.15, 6),
            (canvas.copy(), 1.0,  0),
        ]
        for _, a, blur in layers:
            tmp = canvas.copy()
            draw_fn(tmp, color)
            if blur:
                tmp = cv2.GaussianBlur(tmp, (blur*2+1, blur*2+1), 0)
            cv2.addWeighted(tmp, a, canvas, 1-a, 0, canvas)

    @classmethod
    def render(cls, canvas, result: ShapeResult, color, size, tool_id):
        c = color
        t = max(2, size // 3)
        name = result.name

        if name == "triangle":
            verts = result.verts
            pts   = cls._equilateral_from_verts(verts)
            if tool_id == 1:  # neon
                for s in [8, 4, 1]:
                    cv2.polylines(canvas, [pts], True, c, s, cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [pts], True, c, t, cv2.LINE_AA)

        elif name in ("square", "rectangle"):
            x, y, w, h = result.bbox
            if name == "square":
                side = max(w, h)
                cx_, cy_ = result.center
                pts = np.array([
                    [cx_ - side//2, cy_ - side//2],
                    [cx_ + side//2, cy_ - side//2],
                    [cx_ + side//2, cy_ + side//2],
                    [cx_ - side//2, cy_ + side//2],
                ], dtype=np.int32)
            else:
                pts = np.array([
                    [x,   y],
                    [x+w, y],
                    [x+w, y+h],
                    [x,   y+h],
                ], dtype=np.int32)
            if tool_id == 1:
                for s in [8, 4, 1]:
                    cv2.polylines(canvas, [pts], True, c, s, cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [pts], True, c, t, cv2.LINE_AA)

        elif name == "circle":
            cx_, cy_ = result.center
            r = result.radius
            if tool_id == 1:
                for s, a in [(10, 0.06), (5, 0.18), (t, 1.0)]:
                    ov = canvas.copy()
                    cv2.circle(ov, (cx_, cy_), r, c, s, cv2.LINE_AA)
                    cv2.addWeighted(ov, a, canvas, 1-a, 0, canvas)
            else:
                cv2.circle(canvas, (cx_, cy_), r, c, t, cv2.LINE_AA)

        elif name == "line":
            p1 = tuple(result.verts[0][0])
            p2 = tuple(result.verts[1][0])
            if tool_id == 1:
                for s in [8, 4, t]:
                    cv2.line(canvas, p1, p2, c, s, cv2.LINE_AA)
            else:
                cv2.line(canvas, p1, p2, c, t*2, cv2.LINE_AA)

    @staticmethod
    def _equilateral_from_verts(verts) -> np.ndarray:
        """Use the convex hull triangle as-is (already simplified by approxPolyDP)."""
        return verts.reshape(-1, 1, 2).astype(np.int32)

    @staticmethod
    def label(name: str) -> str:
        icons = {
            "triangle":  "△ Üçgen",
            "square":    "□ Kare",
            "rectangle": "▭ Dikdörtgen",
            "circle":    "○ Daire",
            "line":      "╌ Çizgi",
        }
        return icons.get(name, "")


# ═══════════════════════════════════════════════════════════════════════════════
#  TOOLS
# ═══════════════════════════════════════════════════════════════════════════════
def _glow_line(canvas, p1, p2, color, size):
    for lsz, a in [(size*4, 0.06), (size*2, 0.15), (size, 1.0)]:
        ov = canvas.copy()
        cv2.line(ov, p1, p2, color, max(1,lsz))
        cv2.addWeighted(ov, a, canvas, 1-a, 0, canvas)
    cv2.line(canvas, p1, p2, (255,255,255), max(1,size//3), cv2.LINE_AA)


def _spray(canvas, x, y, color, size, density=55):
    for _ in range(density):
        angle  = random.uniform(0, 2*math.pi)
        radius = random.gauss(0, size*0.5)
        sx = int(x + radius*math.cos(angle))
        sy = int(y + radius*math.sin(angle))
        if 0 <= sx < W and 0 <= sy < H:
            canvas[sy, sx] = color


def _rainbow_color(t):
    h   = (t * 60) % 360
    hsv = np.uint8([[[int(h/2), 230, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _pixel_line(canvas, p1, p2, color, size):
    dist  = max(abs(p2[0]-p1[0]), abs(p2[1]-p1[1]))
    steps = max(dist//size, 1)
    for i in range(steps+1):
        tt = i/steps
        px = int(p1[0]+(p2[0]-p1[0])*tt)
        py = int(p1[1]+(p2[1]-p1[1])*tt)
        px = (px//size)*size
        py = (py//size)*size
        cv2.rectangle(canvas, (px,py), (px+size-1,py+size-1), color, -1)


def apply_tool(canvas, tool_id, p1, p2, color, size, t):
    if p1 is None or p2 is None:
        return
    if tool_id == 0:
        cv2.line(canvas, p1, p2, color, size, cv2.LINE_AA)
    elif tool_id == 1:
        _glow_line(canvas, p1, p2, color, size)
    elif tool_id == 2:
        _spray(canvas, p2[0], p2[1], color, size)
    elif tool_id == 3:
        cv2.line(canvas, p1, p2, _rainbow_color(t), size, cv2.LINE_AA)
    elif tool_id == 4:
        cv2.line(canvas, p1, p2, (0,0,0), size*3, cv2.LINE_AA)
    elif tool_id == 5:
        speed = math.hypot(p2[0]-p1[0], p2[1]-p1[1]) + 1
        w_ink = max(1, int(size*1.6/(1+speed*0.08)))
        cv2.line(canvas, p1, p2, color, w_ink, cv2.LINE_AA)
    elif tool_id == 6:
        _pixel_line(canvas, p1, p2, color, max(8,size))


# ═══════════════════════════════════════════════════════════════════════════════
#  GESTURE DETECTOR
# ═══════════════════════════════════════════════════════════════════════════════
class GestureDetector:
    @staticmethod
    def _up(lm, tip, pip): return lm[tip].y < lm[pip].y

    @classmethod
    def detect(cls, lm) -> str:
        idx = cls._up(lm, 8,  6)
        mid = cls._up(lm, 12, 10)
        rng = cls._up(lm, 16, 14)
        pnk = cls._up(lm, 20, 18)
        if idx and not mid and not rng and not pnk: return "draw"
        if idx and mid and not rng and not pnk:     return "hover"
        if not idx and not mid and not rng and not pnk: return "fist"
        return "other"


# ═══════════════════════════════════════════════════════════════════════════════
#  HUD RENDERER
# ═══════════════════════════════════════════════════════════════════════════════
class HUDRenderer:
    def __init__(self):
        self._notif     = ""
        self._notif_end = 0.0
        self._notif_col = _ACC2

    def notify(self, msg, duration=1.6, color=None):
        self._notif     = msg
        self._notif_end = time.perf_counter() + duration
        self._notif_col = color or _ACC2

    @staticmethod
    def _blend(img, x1,y1,x2,y2, color, alpha):
        ov = img.copy()
        cv2.rectangle(ov,(x1,y1),(x2,y2),color,-1)
        cv2.addWeighted(ov,alpha,img,1-alpha,0,img)

    @staticmethod
    def _border(img,x1,y1,x2,y2,color,thick=1):
        cv2.rectangle(img,(x1,y1),(x2,y2),color,thick,cv2.LINE_AA)

    @staticmethod
    def _text(img,txt,pos,scale=0.55,color=_FG,thick=1):
        cv2.putText(img,txt,pos,cv2.FONT_HERSHEY_DUPLEX,scale,(0,0,0),thick+2,cv2.LINE_AA)
        cv2.putText(img,txt,pos,cv2.FONT_HERSHEY_DUPLEX,scale,color,thick,cv2.LINE_AA)

    def _topbar(self, img, fps, gesture, tool_id):
        self._blend(img,0,0,W,58,_BG,0.78)
        self._border(img,0,0,W,58,_ACC1,1)
        fc = (60,220,120) if fps>=24 else (30,200,255)
        self._text(img,f"FPS {fps:4.0f}",(14,38),0.80,fc,2)

        gmap = {"draw":"✏  DRAW","hover":"☝  HOVER","fist":"✊  UNDO","other":"…"}
        gc   = {"draw":_ACC2,"hover":(200,200,60),"fist":(60,80,255),"other":_DIM}
        glabel = gmap.get(gesture,"…")
        gcolor = gc.get(gesture,_DIM)
        gx = W//2-80
        self._blend(img,gx-10,6,gx+170,52,_PANEL,0.85)
        self._border(img,gx-10,6,gx+170,52,gcolor,1)
        self._text(img,glabel,(gx,38),0.88,gcolor,2)

        tname = TOOL_INFO[tool_id][0]
        tx = W-170
        self._blend(img,tx-10,6,tx+155,52,_PANEL,0.85)
        self._border(img,tx-10,6,tx+155,52,_ACC1,1)
        self._text(img,f"[{TOOL_INFO[tool_id][1]}] {tname}",(tx,38),0.80,_ACC1,2)

    def _palette(self, img, color_idx, tool_id):
        px,py = 12,70
        sw,pd = 36,7
        panel_h = len(PALETTE)*(sw+pd)+14
        self._blend(img,px-6,py-6,px+sw+10,py+panel_h,_PANEL,0.82)
        self._border(img,px-6,py-6,px+sw+10,py+panel_h,_DIM)
        for i,(_,bgr) in enumerate(PALETTE):
            cy_ = py+i*(sw+pd)+sw//2
            cx_ = px+sw//2
            cv2.circle(img,(cx_,cy_),sw//2,bgr,-1,cv2.LINE_AA)
            if i==color_idx and tool_id!=4:
                cv2.circle(img,(cx_,cy_),sw//2+5,(255,255,255),2,cv2.LINE_AA)
                cv2.circle(img,(cx_,cy_),sw//2+8,bgr,1,cv2.LINE_AA)

    def _brushes(self, img, brush_idx):
        bx = W-50; by=70; pd=10
        mr = BRUSH_SIZES[-1]//2
        ph = len(BRUSH_SIZES)*(mr*2+pd)+14
        self._blend(img,bx-mr-12,by-6,bx+mr+6,by+ph,_PANEL,0.82)
        self._border(img,bx-mr-12,by-6,bx+mr+6,by+ph,_DIM)
        for i,sz in enumerate(BRUSH_SIZES):
            cy_ = by+i*(mr*2+pd)+mr
            r   = sz//2
            cv2.circle(img,(bx,cy_),max(2,r),_DIM,-1,cv2.LINE_AA)
            if i==brush_idx:
                cv2.circle(img,(bx,cy_),max(2,r)+4,(255,255,255),2,cv2.LINE_AA)

    def _tools(self, img, tool_id):
        cols=len(TOOL_INFO); tw=114
        total=cols*tw; sx=(W-total)//2; ty=H-56
        self._blend(img,sx-8,ty-8,sx+total+8,H-6,_PANEL,0.82)
        self._border(img,sx-8,ty-8,sx+total+8,H-6,_DIM)
        for i,(name,key) in enumerate(TOOL_INFO):
            bx1=sx+i*tw; bx2=bx1+tw-4; sel=(i==tool_id)
            if sel:
                self._blend(img,bx1,ty,bx2,H-8,_ACC1,0.90)
                self._border(img,bx1,ty,bx2,H-8,_ACC1,1)
            tc=(255,255,255) if sel else _DIM
            self._text(img,f"{key}:{name}",(bx1+tw//2-28,ty+28),0.52,tc,1)

    def _undo_bar(self, img, held_since):
        if held_since is None: return
        p = min(1.0,(time.perf_counter()-held_since)/FIST_HOLD)
        bw=int(250*p); bx=W//2-125; by=H//2-28
        self._blend(img,bx-4,by-4,bx+254,by+36,(20,20,60),0.8)
        self._blend(img,bx,by,bx+bw,by+28,(60,80,255),0.95)
        self._border(img,bx-4,by-4,bx+254,by+36,(80,80,255))
        self._text(img,"UNDO…",(bx+90,by+22),0.75,(220,200,255),2)

    def _notif_toast(self, img):
        if time.perf_counter()>self._notif_end: return
        rem=self._notif_end-time.perf_counter()
        a=min(1.0,rem*3)
        nx=W//2-180; ny=68
        ov=img.copy()
        cv2.rectangle(ov,(nx-12,ny),(nx+370,ny+48),(12,20,50),-1)
        cv2.addWeighted(ov,a*0.90,img,1-a*0.90,0,img)
        self._border(img,nx-12,ny,nx+370,ny+48,self._notif_col,2)
        self._text(img,self._notif,(nx,ny+32),0.78,self._notif_col,2)

    @staticmethod
    def draw_cursor(img,x,y,size,color,drawing,t):
        r=size+6; pulse=int(4*abs(math.sin(t*4)))
        cv2.circle(img,(x,y),r+pulse,color,1,cv2.LINE_AA)
        cv2.circle(img,(x,y),r,color,2,cv2.LINE_AA)
        if drawing:
            cv2.circle(img,(x,y),size//2,color,-1,cv2.LINE_AA)
        else:
            cv2.line(img,(x-r-4,y),(x+r+4,y),color,1,cv2.LINE_AA)
            cv2.line(img,(x,y-r-4),(x,y+r+4),color,1,cv2.LINE_AA)

    def render(self,img,fps,gesture,tool_id,color_idx,brush_idx,fist_since,t):
        self._topbar(img,fps,gesture,tool_id)
        self._palette(img,color_idx,tool_id)
        self._brushes(img,brush_idx)
        self._tools(img,tool_id)
        self._undo_bar(img,fist_since)
        self._notif_toast(img)


# ═══════════════════════════════════════════════════════════════════════════════
#  SHAPE OVERLAY ANIMATOR  – briefly shows the recognized shape name on screen
# ═══════════════════════════════════════════════════════════════════════════════
class ShapeAnimator:
    """Flash a large centered label when a shape is detected."""

    def __init__(self):
        self._label  = ""
        self._end    = 0.0
        self._center = (W//2, H//2)

    def trigger(self, label: str, center=None):
        self._label  = label
        self._end    = time.perf_counter() + 1.8
        self._center = center or (W//2, H//2)

    def draw(self, img):
        if time.perf_counter() > self._end:
            return
        rem = self._end - time.perf_counter()
        a   = min(1.0, rem * 2.5)
        cx, cy = self._center
        cx = max(200, min(W-200, cx))
        cy = max(80,  min(H-80,  cy))
        ov = img.copy()
        cv2.putText(ov, self._label, (cx-len(self._label)*14, cy+16),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, (0,0,0), 8, cv2.LINE_AA)
        cv2.addWeighted(ov, a*0.5, img, 1-a*0.5, 0, img)
        cv2.putText(img, self._label, (cx-len(self._label)*14, cy+16),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, _ACC3, 3, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════════
#  LANDMARKER
# ═══════════════════════════════════════════════════════════════════════════════
def build_landmarker():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    opts = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.50,
    )
    return HandLandmarker.create_from_options(opts)


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPOSITE
# ═══════════════════════════════════════════════════════════════════════════════
def composite(frame, canvas):
    gray    = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
    inv3    = cv2.cvtColor(cv2.bitwise_not(mask), cv2.COLOR_GRAY2BGR)
    mask3   = cv2.cvtColor(mask,                  cv2.COLOR_GRAY2BGR)
    bg      = cv2.bitwise_and(frame, inv3)
    bloom   = cv2.GaussianBlur(canvas, (11,11), 0)
    mixed   = cv2.addWeighted(canvas, 0.82, bloom, 0.18, 0)
    fg      = cv2.bitwise_and(mixed, mask3)
    return cv2.add(bg, fg)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    cam        = ThreadedCamera()
    fps_ctr    = FPSCounter()
    smoother   = Smoother(alpha=0.5)
    cm         = CanvasManager()
    hud        = HUDRenderer()
    gd         = GestureDetector()
    recognizer = ShapeRecognizer()
    renderer   = ShapeRenderer()
    animator   = ShapeAnimator()
    stroke_buf = StrokeBuffer()

    color_idx   = 0
    brush_idx   = 2
    tool_id     = 0
    fist_since  = None
    prev_gesture= "none"
    stroke_on   = False
    prev_pt     = None
    t0          = time.perf_counter()

    hud.notify("✦ Hand Draw Pro v3.0  –  Ready!", 2.5)

    with build_landmarker() as hands:
        while True:
            ok, frame = cam.read()
            if not ok:
                time.sleep(0.004)
                continue

            fps_ctr.tick()
            frame = cv2.flip(frame, 1)
            t     = time.perf_counter() - t0

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mpImage(image_format=ImageFormat.SRGB, data=rgb)
            ts_ms  = int(time.monotonic() * 1000)
            res    = hands.detect_for_video(mp_img, ts_ms)

            gesture = "none"
            cx = cy = None

            if res.hand_landmarks:
                lm      = res.hand_landmarks[0]
                gesture = gd.detect(lm)
                raw_x   = int(lm[8].x * W)
                raw_y   = int(lm[8].y * H)
                cx, cy  = smoother.update(raw_x, raw_y)

                color_bgr  = PALETTE[color_idx][1]
                brush_size = BRUSH_SIZES[brush_idx]

                if gesture == "draw":
                    if not stroke_on:
                        # New stroke begins → snapshot for undo
                        cm.draw_callback()
                        stroke_buf.reset()
                        stroke_on = True
                        prev_pt   = (cx, cy)

                    stroke_buf.add(cx, cy)

                    if prev_pt:
                        apply_tool(cm.canvas, tool_id,
                                   prev_pt, (cx, cy),
                                   color_bgr, brush_size, t)
                    prev_pt = (cx, cy)

                else:
                    # Stroke just ended → try shape recognition
                    if stroke_on:
                        result = recognizer.recognize(stroke_buf)
                        if result.name not in ("none", "other"):
                            # Undo raw stroke, draw clean shape
                            cm.undo()
                            renderer.render(cm.canvas, result,
                                            color_bgr, brush_size, tool_id)
                            label = ShapeRenderer.label(result.name)
                            hud.notify(f"✦ {label} tanındı!", 1.8, _ACC3)
                            animator.trigger(label, result.center)

                        stroke_on = False
                        stroke_buf.reset()
                        prev_pt   = None
                        smoother.reset()

                # Fist → undo
                if gesture == "fist":
                    if fist_since is None:
                        fist_since = time.perf_counter()
                    elif time.perf_counter() - fist_since >= FIST_HOLD:
                        cm.undo()
                        hud.notify("↩  Undone")
                        fist_since = time.perf_counter() + 0.4
                else:
                    fist_since = None

                mp_draw.draw_landmarks(frame, lm, mp_conns)

                if cx and cy:
                    HUDRenderer.draw_cursor(frame, cx, cy,
                                            brush_size, color_bgr,
                                            gesture == "draw", t)
            else:
                if stroke_on:
                    result = recognizer.recognize(stroke_buf)
                    if result.name not in ("none",):
                        cm.undo()
                        renderer.render(cm.canvas, result,
                                        PALETTE[color_idx][1],
                                        BRUSH_SIZES[brush_idx], tool_id)
                        label = ShapeRenderer.label(result.name)
                        hud.notify(f"✦ {label} tanındı!", 1.8, _ACC3)
                        animator.trigger(label, result.center)
                stroke_on  = False
                stroke_buf.reset()
                prev_pt    = None
                fist_since = None
                smoother.reset()

            prev_gesture = gesture

            # ── Composite + HUD ───────────────────────────────────────────
            output = composite(frame, cm.canvas)
            hud.render(output, fps_ctr.fps, gesture, tool_id,
                       color_idx, brush_idx, fist_since, t)
            animator.draw(output)

            cv2.imshow("✦ Hand Draw Pro v3", output)

            # ── Keys ──────────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if   key == ord("q"):
                break
            elif key == ord("c"):
                cm.clear(); hud.notify("🗑  Canvas Cleared")
            elif key == ord("z"):
                cm.undo(); hud.notify("↩  Undone")
            elif key == ord("s"):
                fname = SAVE_DIR / f"drawing_{int(time.time())}.png"
                cv2.imwrite(str(fname), output)
                hud.notify(f"💾  Saved → {fname.name}")
                print(f"[Saved] {fname}")
            elif ord("1") <= key <= ord("7"):
                tool_id = key - ord("1")
                hud.notify(f"Tool: {TOOL_INFO[tool_id][0]}")
            elif key == 81 or key == ord("a"):
                color_idx = (color_idx-1) % len(PALETTE)
                hud.notify(f"Color: {PALETTE[color_idx][0]}")
            elif key == 83 or key == ord("d"):
                color_idx = (color_idx+1) % len(PALETTE)
                hud.notify(f"Color: {PALETTE[color_idx][0]}")
            elif key == 82 or key == ord("w"):
                brush_idx = min(brush_idx+1, len(BRUSH_SIZES)-1)
                hud.notify(f"Brush: {BRUSH_SIZES[brush_idx]}px")
            elif key == 84:
                brush_idx = max(brush_idx-1, 0)
                hud.notify(f"Brush: {BRUSH_SIZES[brush_idx]}px")

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
