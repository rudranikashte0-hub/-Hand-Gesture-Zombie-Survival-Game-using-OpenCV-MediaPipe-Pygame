"""
Hand Gesture Zombie Survival Game
==================================
Control a survivor with your webcam-tracked hand and fight off waves of
zombies using real hand gestures (aim, shoot, reload, special attack, move).

Tech stack: OpenCV (webcam), MediaPipe (hand tracking), Pygame (game engine).

Run:
    pip install pygame opencv-python mediapipe numpy
    python zombie_gesture_game.py

Keyboard fallback controls are always available (see README section printed
in chat / docstring below):
    A / Left Arrow  -> move left
    D / Right Arrow -> move right
    SPACE           -> shoot
    R               -> reload
    E               -> special attack
    P               -> pause
    ESC             -> quit
"""

import os
import sys
import json
import math
import random
import time
from collections import deque

import numpy as np
import pygame

# ---------------------------------------------------------------------------
# Optional heavy imports (OpenCV / MediaPipe). We import them defensively so
# that the game can still be explored (menus etc.) even if a webcam or the
# mediapipe/opencv stack is unavailable on the machine running it.
# ---------------------------------------------------------------------------
try:
    import cv2
    CV2_AVAILABLE = True
except Exception as exc:  # pragma: no cover - environment dependent
    CV2_AVAILABLE = False
    print(f"[WARN] OpenCV not available ({exc}). Webcam / gestures disabled.")

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception as exc:  # pragma: no cover - environment dependent
    MEDIAPIPE_AVAILABLE = False
    print(f"[WARN] MediaPipe not available ({exc}). Webcam / gestures disabled.")


# ===========================================================================
# CONSTANTS
# ===========================================================================
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700
FPS = 30

HIGHSCORE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "highscore.json")

# Colors
BLACK = (10, 10, 15)
WHITE = (240, 240, 240)
RED = (220, 60, 60)
DARK_RED = (140, 20, 20)
GREEN = (70, 200, 100)
DARK_GREEN = (25, 60, 35)
BLUE = (70, 140, 220)
YELLOW = (240, 210, 60)
ORANGE = (240, 140, 40)
GRAY = (90, 90, 100)
DARK_GRAY = (35, 35, 45)
PURPLE = (160, 80, 200)
CYAN = (80, 220, 220)

PLAYER_RADIUS = 26
BULLET_RADIUS = 6
BULLET_SPEED = 900.0  # pixels / second

CAM_PANEL_W = 220
CAM_PANEL_H = 165

# Game states
STATE_START = "start"
STATE_PLAYING = "playing"
STATE_PAUSED = "paused"
STATE_GAMEOVER = "gameover"


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# ===========================================================================
# CAMERA MANAGER
# ===========================================================================
class CameraManager:
    """Handles webcam capture safely, with graceful degradation if no
    camera is available."""

    def __init__(self, cam_index=0, width=320, height=240):
        self.available = False
        self.cap = None
        self.width = width
        self.height = height
        self.last_error = None

        if not CV2_AVAILABLE:
            self.last_error = "OpenCV not installed"
            return

        try:
            self.cap = cv2.VideoCapture(cam_index)
            if not self.cap.isOpened():
                self.last_error = "Could not open webcam (index %d)" % cam_index
                self.cap = None
                return
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.available = True
        except Exception as exc:
            self.last_error = str(exc)
            self.cap = None

    def read_frame(self):
        """Returns a mirrored RGB numpy frame, or None on failure."""
        if not self.available or self.cap is None:
            return None
        try:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return None
            frame = cv2.flip(frame, 1)  # mirror for natural interaction
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def release(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


# ===========================================================================
# HAND TRACKER (MediaPipe wrapper)
# ===========================================================================
class HandTracker:
    """Wraps MediaPipe Hands solution with defensive error handling."""

    def __init__(self, min_detection_confidence=0.6, min_tracking_confidence=0.5):
        self.available = False
        self.hands = None
        self.mp_hands = None
        self.mp_drawing = None
        self.last_error = None

        if not MEDIAPIPE_AVAILABLE:
            self.last_error = "MediaPipe not installed"
            return

        try:
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.available = True
        except Exception as exc:
            self.last_error = str(exc)
            self.hands = None

    def process(self, frame_rgb):
        """Returns a list of 21 (x, y, z) normalized landmarks or None."""
        if not self.available or self.hands is None or frame_rgb is None:
            return None
        try:
            frame_rgb.flags.writeable = False
            results = self.hands.process(frame_rgb)
            frame_rgb.flags.writeable = True
            if results and results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                return [(p.x, p.y, p.z) for p in lm.landmark]
            return None
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def close(self):
        if self.hands is not None:
            try:
                self.hands.close()
            except Exception:
                pass


# ===========================================================================
# GESTURE DETECTOR
# ===========================================================================
class GestureDetector:
    """Interprets raw hand landmarks into discrete/continuous game inputs.

    Landmark indices (MediaPipe convention):
        0  wrist
        4  thumb tip        3 thumb ip
        8  index tip        6 index pip
        12 middle tip       10 middle pip
        16 ring tip         14 ring pip
        20 pinky tip        18 pinky pip
    """

    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    INDEX_PIP = 6
    MIDDLE_TIP = 12
    MIDDLE_PIP = 10
    RING_TIP = 16
    RING_PIP = 14
    PINKY_TIP = 20
    PINKY_PIP = 18

    PINCH_THRESHOLD = 0.06          # normalized distance thumb-index
    FIST_CURL_THRESHOLD = 0.0       # tip below pip in normalized y => curled
    SMOOTHING_WINDOW = 5
    PINCH_COOLDOWN = 0.35           # seconds between shots
    RELOAD_COOLDOWN = 1.0
    SPECIAL_COOLDOWN = 6.0
    MOVE_DEADZONE = 0.015           # normalized x movement per frame to register move

    def __init__(self):
        self.cursor_history = deque(maxlen=self.SMOOTHING_WINDOW)
        self.wrist_history = deque(maxlen=self.SMOOTHING_WINDOW)
        self.last_pinch_time = -999.0
        self.last_reload_time = -999.0
        self.last_special_time = -999.0
        self.was_pinching = False
        self.was_fist = False
        self.was_open_hand = False
        self.prev_wrist_x = None
        self.current_gesture_name = "NONE"

    @staticmethod
    def _finger_extended(landmarks, tip_idx, pip_idx, wrist):
        """A finger counts as 'extended' if its tip is meaningfully farther
        from the wrist than its pip joint (works regardless of hand
        orientation, unlike a pure y-comparison)."""
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        d_tip = math.hypot(tip[0] - wrist[0], tip[1] - wrist[1])
        d_pip = math.hypot(pip[0] - wrist[0], pip[1] - wrist[1])
        return d_tip > d_pip * 1.15

    def update(self, landmarks, now):
        """Given normalized landmarks (or None) and current time, return an
        input event dictionary consumed by the Game/Player."""
        events = {
            "cursor": None,        # (x, y) normalized 0..1, smoothed
            "shoot": False,
            "reload": False,
            "special": False,
            "move_dx": 0.0,        # continuous horizontal drive from hand pos
            "gesture_name": "NONE",
        }

        if landmarks is None:
            self.current_gesture_name = "NO HAND"
            events["gesture_name"] = "NO HAND"
            self.prev_wrist_x = None
            return events

        wrist = landmarks[self.WRIST]

        index_ext = self._finger_extended(landmarks, self.INDEX_TIP, self.INDEX_PIP, wrist)
        middle_ext = self._finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_PIP, wrist)
        ring_ext = self._finger_extended(landmarks, self.RING_TIP, self.RING_PIP, wrist)
        pinky_ext = self._finger_extended(landmarks, self.PINKY_TIP, self.PINKY_PIP, wrist)

        thumb_tip = landmarks[self.THUMB_TIP]
        index_tip = landmarks[self.INDEX_TIP]
        pinch_dist = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])
        is_pinching = pinch_dist < self.PINCH_THRESHOLD

        extended_count = sum([index_ext, middle_ext, ring_ext, pinky_ext])
        is_fist = extended_count == 0 and not is_pinching
        is_open_hand = extended_count >= 4

        # --- Smoothed cursor (index fingertip) for aiming ---
        self.cursor_history.append((index_tip[0], index_tip[1]))
        avg_x = sum(p[0] for p in self.cursor_history) / len(self.cursor_history)
        avg_y = sum(p[1] for p in self.cursor_history) / len(self.cursor_history)
        events["cursor"] = (avg_x, avg_y)

        # --- Horizontal movement drive (based on wrist smoothed x) ---
        self.wrist_history.append(wrist[0])
        smooth_wrist_x = sum(self.wrist_history) / len(self.wrist_history)
        if self.prev_wrist_x is not None:
            dx = smooth_wrist_x - self.prev_wrist_x
            if abs(dx) > self.MOVE_DEADZONE:
                events["move_dx"] = clamp(dx * 18.0, -1.0, 1.0)
        self.prev_wrist_x = smooth_wrist_x

        # --- Discrete gesture events (edge triggered + cooldown) ---
        gesture_name = "AIM" if index_ext else "IDLE"

        if is_pinching:
            gesture_name = "PINCH (SHOOT)"
            if (not self.was_pinching) and (now - self.last_pinch_time > self.PINCH_COOLDOWN):
                events["shoot"] = True
                self.last_pinch_time = now
        self.was_pinching = is_pinching

        if is_fist:
            gesture_name = "FIST (RELOAD)"
            if (not self.was_fist) and (now - self.last_reload_time > self.RELOAD_COOLDOWN):
                events["reload"] = True
                self.last_reload_time = now
        self.was_fist = is_fist

        if is_open_hand:
            gesture_name = "OPEN HAND (SPECIAL)"
            if (not self.was_open_hand) and (now - self.last_special_time > self.SPECIAL_COOLDOWN):
                events["special"] = True
                self.last_special_time = now
        self.was_open_hand = is_open_hand

        self.current_gesture_name = gesture_name
        events["gesture_name"] = gesture_name
        return events

    def special_cooldown_remaining(self, now):
        return max(0.0, self.SPECIAL_COOLDOWN - (now - self.last_special_time))

    def special_cooldown_fraction(self, now):
        return 1.0 - clamp(self.special_cooldown_remaining(now) / self.SPECIAL_COOLDOWN, 0.0, 1.0)


# ===========================================================================
# ENTITIES
# ===========================================================================
class Bullet:
    def __init__(self, x, y, vx, vy):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = BULLET_RADIUS
        self.alive = True

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.x < -20 or self.x > SCREEN_WIDTH + 20 or self.y < -20 or self.y > SCREEN_HEIGHT + 20:
            self.alive = False

    def draw(self, surface):
        pygame.draw.circle(surface, YELLOW, (int(self.x), int(self.y)), self.radius)
        pygame.draw.circle(surface, ORANGE, (int(self.x), int(self.y)), self.radius, 1)


class Particle:
    def __init__(self, x, y, color):
        self.x = x
        self.y = y
        angle = random.uniform(0, math.tau)
        speed = random.uniform(60, 260)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.life = random.uniform(0.35, 0.75)
        self.max_life = self.life
        self.color = color
        self.radius = random.uniform(2, 5)

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= 0.92
        self.vy *= 0.92
        self.life -= dt

    @property
    def alive(self):
        return self.life > 0

    def draw(self, surface):
        if self.life <= 0:
            return
        alpha_frac = clamp(self.life / self.max_life, 0.0, 1.0)
        radius = max(1, int(self.radius * alpha_frac))
        color = tuple(int(c * alpha_frac + 0 * (1 - alpha_frac)) for c in self.color)
        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), radius)


ZOMBIE_TYPES = {
    "normal": {"speed": 70, "hp": 1, "radius": 22, "color": (90, 150, 90), "score": 10},
    "fast":   {"speed": 150, "hp": 1, "radius": 18, "color": (200, 190, 70), "score": 15},
    "strong": {"speed": 40, "hp": 3, "radius": 30, "color": (150, 60, 160), "score": 30},
}


class Zombie:
    def __init__(self, x, y, ztype, speed_mult=1.0):
        self.x = x
        self.y = y
        self.ztype = ztype
        spec = ZOMBIE_TYPES[ztype]
        self.speed = spec["speed"] * speed_mult
        self.hp = spec["hp"]
        self.max_hp = spec["hp"]
        self.radius = spec["radius"]
        self.color = spec["color"]
        self.score_value = spec["score"]
        self.alive = True
        self._bob = random.uniform(0, math.tau)

    def update(self, dt, target_pos):
        tx, ty = target_pos
        dx = tx - self.x
        dy = ty - self.y
        d = math.hypot(dx, dy)
        if d > 1e-3:
            self.x += (dx / d) * self.speed * dt
            self.y += (dy / d) * self.speed * dt
        self._bob += dt * 6

    def take_hit(self):
        self.hp -= 1
        if self.hp <= 0:
            self.alive = False
            return True
        return False

    def reached(self, target_pos, threshold):
        return dist((self.x, self.y), target_pos) <= threshold

    def draw(self, surface):
        wobble = math.sin(self._bob) * 3
        # body
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y + wobble)), self.radius)
        pygame.draw.circle(surface, tuple(max(0, c - 40) for c in self.color),
                            (int(self.x), int(self.y + wobble)), self.radius, 2)
        # eyes
        eye_off = self.radius * 0.35
        pygame.draw.circle(surface, RED, (int(self.x - eye_off), int(self.y + wobble - 4)), 3)
        pygame.draw.circle(surface, RED, (int(self.x + eye_off), int(self.y + wobble - 4)), 3)
        # health pips for multi-hit zombies
        if self.max_hp > 1:
            bar_w = self.radius * 2
            bar_x = self.x - self.radius
            bar_y = self.y + wobble - self.radius - 10
            pygame.draw.rect(surface, DARK_GRAY, (bar_x, bar_y, bar_w, 5))
            frac = self.hp / self.max_hp
            pygame.draw.rect(surface, GREEN, (bar_x, bar_y, bar_w * frac, 5))


class Player:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.lives = 3
        self.max_ammo = 8
        self.ammo = self.max_ammo
        self.reloading = False
        self.reload_progress = 0.0
        self.reload_duration = 1.1
        self.radius = PLAYER_RADIUS
        self.invuln_timer = 0.0
        self.shoot_flash = 0.0

    def move(self, dx_norm, dt):
        speed = 480.0
        self.x += dx_norm * speed * dt
        self.x = clamp(self.x, self.radius + 10, SCREEN_WIDTH - self.radius - 10)

    def start_reload(self):
        if not self.reloading and self.ammo < self.max_ammo:
            self.reloading = True
            self.reload_progress = 0.0

    def update(self, dt):
        if self.reloading:
            self.reload_progress += dt
            if self.reload_progress >= self.reload_duration:
                self.ammo = self.max_ammo
                self.reloading = False
        if self.invuln_timer > 0:
            self.invuln_timer -= dt
        if self.shoot_flash > 0:
            self.shoot_flash -= dt

    def try_shoot(self):
        if self.reloading:
            return False
        if self.ammo <= 0:
            return False
        self.ammo -= 1
        self.shoot_flash = 0.08
        return True

    def take_damage(self):
        if self.invuln_timer > 0:
            return False
        self.lives -= 1
        self.invuln_timer = 1.2
        return True

    def draw(self, surface):
        blink = self.invuln_timer > 0 and int(self.invuln_timer * 10) % 2 == 0
        color = (255, 255, 255) if blink else BLUE
        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), self.radius)
        pygame.draw.circle(surface, WHITE, (int(self.x), int(self.y)), self.radius, 2)
        # simple "visor" line to suggest a facing survivor character
        pygame.draw.rect(surface, DARK_GRAY, (self.x - 14, self.y - 6, 28, 8), border_radius=3)
        if self.shoot_flash > 0:
            pygame.draw.circle(surface, YELLOW, (int(self.x), int(self.y - self.radius - 6)), 8)


# ===========================================================================
# UI
# ===========================================================================
class UI:
    def __init__(self):
        pygame.font.init()
        self.font_small = pygame.font.SysFont("consolas", 16)
        self.font_med = pygame.font.SysFont("consolas", 22, bold=True)
        self.font_large = pygame.font.SysFont("consolas", 48, bold=True)
        self.font_huge = pygame.font.SysFont("consolas", 64, bold=True)

    def text(self, surface, s, font, color, pos, center=False):
        img = font.render(s, True, color)
        rect = img.get_rect()
        if center:
            rect.center = pos
        else:
            rect.topleft = pos
        surface.blit(img, rect)
        return rect

    def draw_hud(self, surface, game):
        pad = 14
        # Score / High score / Level
        self.text(surface, f"SCORE: {game.score}", self.font_med, WHITE, (pad, pad))
        self.text(surface, f"HIGH SCORE: {game.high_score}", self.font_small, YELLOW, (pad, pad + 30))
        self.text(surface, f"LEVEL: {game.level}", self.font_small, CYAN, (pad, pad + 50))

        # Lives (hearts as circles)
        for i in range(3):
            cx = pad + 16 + i * 26
            cy = pad + 84
            color = RED if i < game.player.lives else DARK_GRAY
            pygame.draw.circle(surface, color, (cx, cy), 9)

        # Ammo
        ammo_y = pad + 110
        self.text(surface, "AMMO", self.font_small, WHITE, (pad, ammo_y))
        bar_x, bar_y, bar_w, bar_h = pad, ammo_y + 20, 140, 14
        pygame.draw.rect(surface, DARK_GRAY, (bar_x, bar_y, bar_w, bar_h), border_radius=4)
        frac = game.player.ammo / game.player.max_ammo
        col = GREEN if frac > 0.3 else RED
        pygame.draw.rect(surface, col, (bar_x, bar_y, bar_w * frac, bar_h), border_radius=4)
        ammo_label = "RELOADING..." if game.player.reloading else f"{game.player.ammo}/{game.player.max_ammo}"
        self.text(surface, ammo_label, self.font_small, WHITE, (bar_x + bar_w + 10, bar_y - 2))

        # Special cooldown
        sp_y = ammo_y + 44
        self.text(surface, "SPECIAL", self.font_small, WHITE, (pad, sp_y))
        bar_y2 = sp_y + 20
        pygame.draw.rect(surface, DARK_GRAY, (bar_x, bar_y2, bar_w, bar_h), border_radius=4)
        sfrac = game.gestures.special_cooldown_fraction(time.time())
        ready = sfrac >= 0.999
        pygame.draw.rect(surface, (PURPLE if not ready else CYAN), (bar_x, bar_y2, bar_w * sfrac, bar_h), border_radius=4)
        self.text(surface, "READY" if ready else "CHARGING", self.font_small, WHITE, (bar_x + bar_w + 10, bar_y2 - 2))

        # Top-right: FPS + gesture
        fps_str = f"FPS: {int(game.clock.get_fps())}"
        self.text(surface, fps_str, self.font_small, GRAY, (SCREEN_WIDTH - 140, pad))
        gname = game.last_gesture_name
        self.text(surface, f"GESTURE: {gname}", self.font_small, ORANGE, (SCREEN_WIDTH - 300, pad + 22))

        if not (CV2_AVAILABLE and MEDIAPIPE_AVAILABLE and game.camera.available and game.hand_tracker.available):
            self.text(surface, "Webcam/gesture control unavailable - using keyboard",
                      self.font_small, RED, (SCREEN_WIDTH - 420, pad + 44))

        if game.player.reloading:
            self.text(surface, "RELOADING", self.font_med, ORANGE,
                      (SCREEN_WIDTH // 2, SCREEN_HEIGHT - 40), center=True)

    def draw_start_screen(self, surface, game):
        surface.fill(BLACK)
        self._draw_bg_decor(surface)
        self.text(surface, "ZOMBIE HAND SURVIVAL", self.font_huge, RED,
                  (SCREEN_WIDTH // 2, 160), center=True)
        self.text(surface, "Gesture-controlled zombie shooter", self.font_med, WHITE,
                  (SCREEN_WIDTH // 2, 220), center=True)

        lines = [
            "INDEX FINGER UP  -> Aim",
            "PINCH (thumb+index) -> Shoot",
            "FIST -> Reload",
            "OPEN HAND (5 fingers) -> Special Attack",
            "MOVE HAND LEFT/RIGHT -> Move player",
            "",
            "Keyboard backup: A/D move, SPACE shoot, R reload, E special, P pause",
        ]
        y = 300
        for line in lines:
            self.text(surface, line, self.font_small, CYAN if line else WHITE,
                      (SCREEN_WIDTH // 2, y), center=True)
            y += 24

        self.text(surface, "PRESS ENTER / SPACE TO START", self.font_med, GREEN,
                  (SCREEN_WIDTH // 2, y + 30), center=True)
        self.text(surface, "PRESS ESC TO QUIT", self.font_small, GRAY,
                  (SCREEN_WIDTH // 2, y + 62), center=True)

        if not (CV2_AVAILABLE and MEDIAPIPE_AVAILABLE):
            self.text(surface, "Webcam/MediaPipe not detected - keyboard controls will be used",
                      self.font_small, RED, (SCREEN_WIDTH // 2, y + 94), center=True)

    def draw_pause_screen(self, surface):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        surface.blit(overlay, (0, 0))
        self.text(surface, "PAUSED", self.font_huge, WHITE, (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 30), center=True)
        self.text(surface, "Press P to resume", self.font_med, GRAY,
                  (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 30), center=True)

    def draw_gameover_screen(self, surface, game):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 190))
        surface.blit(overlay, (0, 0))
        self.text(surface, "GAME OVER", self.font_huge, RED, (SCREEN_WIDTH // 2, 220), center=True)
        self.text(surface, f"Final Score: {game.score}", self.font_large, WHITE,
                  (SCREEN_WIDTH // 2, 300), center=True)
        self.text(surface, f"High Score: {game.high_score}", self.font_med, YELLOW,
                  (SCREEN_WIDTH // 2, 350), center=True)
        self.text(surface, "PRESS ENTER / SPACE TO RESTART", self.font_med, GREEN,
                  (SCREEN_WIDTH // 2, 420), center=True)
        self.text(surface, "PRESS ESC TO QUIT", self.font_small, GRAY,
                  (SCREEN_WIDTH // 2, 452), center=True)

    def _draw_bg_decor(self, surface):
        for i in range(40):
            x = (i * 137) % SCREEN_WIDTH
            y = (i * 89) % SCREEN_HEIGHT
            r = 1 + (i % 3)
            pygame.draw.circle(surface, DARK_GRAY, (x, y), r)


# ===========================================================================
# MAIN GAME CLASS
# ===========================================================================
class Game:
    PLAYER_HIT_DISTANCE = 40

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Hand Gesture Zombie Survival")
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.ui = UI()

        self.camera = CameraManager()
        self.hand_tracker = HandTracker()
        self.gestures = GestureDetector()

        self.state = STATE_START
        self.high_score = self._load_high_score()

        self.cam_surface = None  # pygame surface for webcam overlay
        self.last_gesture_name = "NONE"
        self.last_landmarks = None  # for optional skeleton overlay

        self.screen_shake_timer = 0.0
        self.screen_shake_strength = 0.0

        self._reset_game_state()

    # -------------------------------------------------------------
    def _reset_game_state(self):
        self.player = Player(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 90)
        self.zombies = []
        self.bullets = []
        self.particles = []
        self.score = 0
        self.level = 1
        self.spawn_timer = 0.0
        self.spawn_interval = 1.8
        self.difficulty_timer = 0.0
        self.crosshair_pos = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        self.gestures = GestureDetector()

    # -------------------------------------------------------------
    def _load_high_score(self):
        try:
            if os.path.exists(HIGHSCORE_FILE):
                with open(HIGHSCORE_FILE, "r") as f:
                    data = json.load(f)
                    return int(data.get("high_score", 0))
        except Exception as exc:
            print(f"[WARN] Could not load high score: {exc}")
        return 0

    def _save_high_score(self):
        try:
            with open(HIGHSCORE_FILE, "w") as f:
                json.dump({"high_score": self.high_score}, f)
        except Exception as exc:
            print(f"[WARN] Could not save high score: {exc}")

    # -------------------------------------------------------------
    def trigger_screen_shake(self, strength=12.0, duration=0.35):
        self.screen_shake_strength = strength
        self.screen_shake_timer = duration

    def _shake_offset(self):
        if self.screen_shake_timer <= 0:
            return (0, 0)
        s = self.screen_shake_strength * (self.screen_shake_timer / 0.35)
        return (random.uniform(-s, s), random.uniform(-s, s))

    # -------------------------------------------------------------
    def spawn_zombie(self):
        side = random.choice(["top", "left", "right"])
        if side == "top":
            x = random.uniform(40, SCREEN_WIDTH - 40)
            y = -30
        elif side == "left":
            x = -30
            y = random.uniform(40, SCREEN_HEIGHT * 0.6)
        else:
            x = SCREEN_WIDTH + 30
            y = random.uniform(40, SCREEN_HEIGHT * 0.6)

        roll = random.random()
        if roll < 0.55:
            ztype = "normal"
        elif roll < 0.82:
            ztype = "fast"
        else:
            ztype = "strong"

        speed_mult = 1.0 + (self.level - 1) * 0.12
        self.zombies.append(Zombie(x, y, ztype, speed_mult))

    def spawn_particles(self, x, y, color, count=14):
        for _ in range(count):
            self.particles.append(Particle(x, y, color))

    # -------------------------------------------------------------
    def handle_shoot(self):
        if not self.player.try_shoot():
            return
        px, py = self.player.x, self.player.y
        tx, ty = self.crosshair_pos
        dx, dy = tx - px, ty - (py - 20)
        d = math.hypot(dx, dy)
        if d < 1e-3:
            dx, dy = 0, -1
            d = 1
        vx, vy = (dx / d) * BULLET_SPEED, (dy / d) * BULLET_SPEED
        self.bullets.append(Bullet(px, py - 20, vx, vy))

    def handle_special(self):
        px, py = self.player.x, self.player.y
        radius = 260
        killed_any = False
        for z in self.zombies:
            if dist((z.x, z.y), (px, py)) <= radius:
                self.spawn_particles(z.x, z.y, z.color, count=16)
                z.alive = False
                self.score += z.score_value
                killed_any = True
        self.zombies = [z for z in self.zombies if z.alive]
        if killed_any:
            self.trigger_screen_shake(strength=18.0, duration=0.45)

    # -------------------------------------------------------------
    def update_camera_and_gestures(self):
        events = None
        if self.camera.available and self.hand_tracker.available:
            frame = self.camera.read_frame()
            if frame is not None:
                landmarks = self.hand_tracker.process(frame)
                self.last_landmarks = landmarks
                now = time.time()
                events = self.gestures.update(landmarks, now)

                # Build small pygame surface for webcam overlay panel
                try:
                    small = np.array(pygame.transform.smoothscale(
                        pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2))),
                        (CAM_PANEL_W, CAM_PANEL_H)
                    ))
                    surf = pygame.surfarray.make_surface(np.transpose(small, (1, 0, 2)))
                    self.cam_surface = surf
                except Exception:
                    self.cam_surface = None
            else:
                self.last_landmarks = None
        return events

    def apply_gesture_events(self, events, dt):
        if events is None:
            return
        self.last_gesture_name = events["gesture_name"]

        if events["cursor"] is not None:
            cx = events["cursor"][0] * SCREEN_WIDTH
            cy = events["cursor"][1] * SCREEN_HEIGHT
            self.crosshair_pos = (cx, cy)

        if events["move_dx"]:
            self.player.move(events["move_dx"], dt)

        if events["shoot"]:
            self.handle_shoot()

        if events["reload"]:
            self.player.start_reload()

        if events["special"]:
            self.handle_special()

    # -------------------------------------------------------------
    def handle_keyboard_input(self, dt, keys):
        # Continuous movement
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            self.player.move(-1.0, dt)
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            self.player.move(1.0, dt)

    def handle_keydown(self, key):
        if self.state == STATE_PLAYING:
            if key == pygame.K_SPACE:
                self.crosshair_pos = pygame.mouse.get_pos() if self.last_landmarks is None else self.crosshair_pos
                self.handle_shoot()
            elif key == pygame.K_r:
                self.player.start_reload()
            elif key == pygame.K_e:
                self.handle_special()
            elif key == pygame.K_p:
                self.state = STATE_PAUSED
        elif self.state == STATE_PAUSED:
            if key == pygame.K_p:
                self.state = STATE_PLAYING
        elif self.state == STATE_START:
            if key in (pygame.K_RETURN, pygame.K_SPACE):
                self._reset_game_state()
                self.state = STATE_PLAYING
        elif self.state == STATE_GAMEOVER:
            if key in (pygame.K_RETURN, pygame.K_SPACE):
                self._reset_game_state()
                self.state = STATE_PLAYING

    # -------------------------------------------------------------
    def update_playing(self, dt):
        # difficulty scaling
        self.difficulty_timer += dt
        if self.difficulty_timer > 12.0:
            self.difficulty_timer = 0.0
            self.level += 1
            self.spawn_interval = max(0.45, self.spawn_interval * 0.88)

        # spawn zombies
        self.spawn_timer += dt
        if self.spawn_timer >= self.spawn_interval:
            self.spawn_timer = 0.0
            self.spawn_zombie()

        self.player.update(dt)

        # update zombies + collide with player
        target = (self.player.x, self.player.y)
        for z in self.zombies:
            z.update(dt, target)
            if z.reached(target, self.PLAYER_HIT_DISTANCE):
                if self.player.take_damage():
                    self.spawn_particles(z.x, z.y, RED, count=10)
                    self.trigger_screen_shake(10.0, 0.3)
                z.alive = False

        # update bullets
        for b in self.bullets:
            b.update(dt)

        # bullet-zombie collision
        for b in self.bullets:
            if not b.alive:
                continue
            for z in self.zombies:
                if not z.alive:
                    continue
                if dist((b.x, b.y), (z.x, z.y)) <= (b.radius + z.radius):
                    b.alive = False
                    destroyed = z.take_hit()
                    if destroyed:
                        self.score += z.score_value
                        self.spawn_particles(z.x, z.y, z.color, count=14)
                    else:
                        self.spawn_particles(b.x, b.y, WHITE, count=4)
                    break

        self.zombies = [z for z in self.zombies if z.alive]
        self.bullets = [b for b in self.bullets if b.alive]

        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.alive]

        if self.screen_shake_timer > 0:
            self.screen_shake_timer -= dt

        if self.player.lives <= 0:
            self.state = STATE_GAMEOVER
            if self.score > self.high_score:
                self.high_score = self.score
                self._save_high_score()

    # -------------------------------------------------------------
    def draw_background(self, surface):
        surface.fill((18, 20, 26))
        # simple ground gradient near bottom
        ground_rect = pygame.Rect(0, SCREEN_HEIGHT - 140, SCREEN_WIDTH, 140)
        pygame.draw.rect(surface, (26, 30, 24), ground_rect)
        for i in range(0, SCREEN_WIDTH, 40):
            pygame.draw.line(surface, (34, 40, 32), (i, SCREEN_HEIGHT - 140), (i, SCREEN_HEIGHT), 1)

    def draw_crosshair(self, surface):
        x, y = self.crosshair_pos
        pygame.draw.circle(surface, CYAN, (int(x), int(y)), 14, 2)
        pygame.draw.line(surface, CYAN, (x - 20, y), (x - 8, y), 2)
        pygame.draw.line(surface, CYAN, (x + 8, y), (x + 20, y), 2)
        pygame.draw.line(surface, CYAN, (x, y - 20), (x, y - 8), 2)
        pygame.draw.line(surface, CYAN, (x, y + 8), (x, y + 20), 2)

    def draw_webcam_panel(self, surface):
        px, py = SCREEN_WIDTH - CAM_PANEL_W - 16, SCREEN_HEIGHT - CAM_PANEL_H - 16
        panel_rect = pygame.Rect(px - 4, py - 4, CAM_PANEL_W + 8, CAM_PANEL_H + 8)
        panel_bg = pygame.Surface((panel_rect.w, panel_rect.h), pygame.SRCALPHA)
        panel_bg.fill((0, 0, 0, 140))
        surface.blit(panel_bg, panel_rect.topleft)
        pygame.draw.rect(surface, GRAY, panel_rect, 2)

        if self.cam_surface is not None:
            cam_surf = self.cam_surface.copy()
            cam_surf.set_alpha(230)
            surface.blit(cam_surf, (px, py))
        else:
            msg = "NO CAMERA" if not self.camera.available else "NO HAND"
            self.ui.text(surface, msg, self.ui.font_small, RED,
                         (px + CAM_PANEL_W // 2, py + CAM_PANEL_H // 2), center=True)

    def draw_playing(self, surface):
        shake = self._shake_offset()
        world = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.draw_background(world)

        for p in self.particles:
            p.draw(world)
        for z in self.zombies:
            z.draw(world)
        for b in self.bullets:
            b.draw(world)
        self.player.draw(world)
        self.draw_crosshair(world)

        surface.blit(world, shake)

        self.ui.draw_hud(surface, self)
        self.draw_webcam_panel(surface)

    # -------------------------------------------------------------
    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            dt = min(dt, 0.05)  # avoid huge steps on lag spikes

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    else:
                        self.handle_keydown(event.key)

            gesture_events = None
            if self.state == STATE_PLAYING:
                gesture_events = self.update_camera_and_gestures()
                keys = pygame.key.get_pressed()
                self.handle_keyboard_input(dt, keys)
                self.apply_gesture_events(gesture_events, dt)
                self.update_playing(dt)
            elif self.state in (STATE_START, STATE_GAMEOVER, STATE_PAUSED):
                # Keep camera warm so the transition into play is instant,
                # but ignore gameplay-affecting events.
                if self.camera.available and self.hand_tracker.available:
                    self.update_camera_and_gestures()

            # ---- draw ----
            if self.state == STATE_START:
                self.ui.draw_start_screen(self.screen, self)
            elif self.state == STATE_PLAYING:
                self.draw_playing(self.screen)
            elif self.state == STATE_PAUSED:
                self.draw_playing(self.screen)
                self.ui.draw_pause_screen(self.screen)
            elif self.state == STATE_GAMEOVER:
                self.draw_playing(self.screen)
                self.ui.draw_gameover_screen(self.screen, self)

            pygame.display.flip()

        self.shutdown()

    def shutdown(self):
        self.camera.release()
        self.hand_tracker.close()
        pygame.quit()


# ===========================================================================
# ENTRY POINT
# ===========================================================================
def main():
    try:
        game = Game()
        game.run()
    except Exception as exc:
        print(f"[FATAL] Game crashed: {exc}")
        import traceback
        traceback.print_exc()
        pygame.quit()
        sys.exit(1)


if __name__ == "__main__":
    main()
