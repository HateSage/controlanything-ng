"""
ControlAnything-NG — gesture + voice control for simulated home devices.

Pipeline: synthetic 21-point hand-landmark frames -> gesture classification
by finger-extension geometry -> profile mapping (gesture -> device action,
with safety confirmation for hazardous devices) -> simulated device
registry -> event log. Plus an English/Pidgin voice-command parser.

Standard library only. Devices and landmarks are simulated; no real
Bluetooth/USB/camera integration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


# ---------------------------------------------------------------- gestures

class Gesture(Enum):
    OPEN_PALM = "open_palm"
    FIST = "fist"
    POINT = "point"
    PINCH = "pinch"
    THUMBS_UP = "thumbs_up"
    TWO_FINGER = "two_finger"      # index + middle up (swipe pose)
    UNKNOWN = "unknown"


# 21-point hand layout (MediaPipe-style indexing, coordinates only):
# 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20.
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
Point = tuple[float, float]


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_extended(landmarks: list[Point], finger: str) -> bool:
    """Extended if the fingertip is clearly farther from the wrist
    than the finger's middle joint (scale-free, works at any hand size)."""
    wrist = landmarks[0]
    _base, _knuckle, mid, tip = FINGERS[finger]
    return _dist(landmarks[tip], wrist) > 1.18 * _dist(landmarks[mid], wrist)


def classify_gesture(landmarks: list[Point]) -> Gesture:
    if len(landmarks) != 21:
        raise ValueError(f"expected 21 landmarks, got {len(landmarks)}")
    ext = {name: finger_extended(landmarks, name) for name in FINGERS}
    # pinch first: thumb tip touching index tip, other fingers up-ish
    pinch_dist = _dist(landmarks[4], landmarks[8])
    hand_scale = _dist(landmarks[0], landmarks[9]) or 1.0
    if pinch_dist < 0.22 * hand_scale and ext["middle"]:
        return Gesture.PINCH
    fingers_up = [ext[f] for f in ("index", "middle", "ring", "pinky")]
    if all(fingers_up) and ext["thumb"]:
        return Gesture.OPEN_PALM
    if not any(fingers_up) and not ext["thumb"]:
        return Gesture.FIST
    if ext["thumb"] and not any(fingers_up):
        return Gesture.THUMBS_UP
    if ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return Gesture.POINT
    if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
        return Gesture.TWO_FINGER
    return Gesture.UNKNOWN


def swipe_direction(frames: list[list[Point]]) -> str | None:
    """Direction of wrist travel across frames: 'left'/'right'/'up'/'down'
    or None if the hand stayed roughly still."""
    if len(frames) < 2:
        return None
    x0, y0 = frames[0][0]
    x1, y1 = frames[-1][0]
    dx, dy = x1 - x0, y1 - y0
    if max(abs(dx), abs(dy)) < 0.08:   # normalised-coordinate threshold
        return None
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


# ------------------------------------------------------- synthetic poses
# Hand-built poses in normalised coordinates (x right, y down), wrist at
# (0.50, 0.85). Extended fingers reach up; folded fingers curl back down.

def _pose(extended: set[str], pinch: bool = False,
          wrist: Point = (0.50, 0.85)) -> list[Point]:
    wx, wy = wrist
    # base (knuckle row) x-offsets per finger
    bases = {"thumb": (-0.16, -0.10), "index": (-0.09, -0.28),
             "middle": (-0.03, -0.30), "ring": (0.03, -0.28),
             "pinky": (0.09, -0.24)}
    pts: list[Point] = [(0.0, 0.0)] * 21
    pts[0] = wrist
    for name, idxs in FINGERS.items():
        bx, by = wx + bases[name][0], wy + bases[name][1]
        if name in extended:
            # straight finger pointing up (thumb points up-left)
            step = (-0.05, -0.09) if name == "thumb" else (0.0, -0.09)
            for i, idx in enumerate(idxs):
                pts[idx] = (bx + step[0] * i, by + step[1] * i)
        else:
            # curled: rises slightly then folds back toward the palm
            curl = [(0.0, 0.0), (0.0, -0.05), (0.01, -0.02), (0.02, 0.03)]
            for (ox, oy), idx in zip(curl, idxs):
                pts[idx] = (bx + ox, by + oy)
    if pinch:
        # bring thumb tip and index tip together above the palm
        meet = (wx - 0.06, wy - 0.42)
        pts[8] = meet
        pts[4] = (meet[0] + 0.01, meet[1] + 0.01)
    return pts


def synthetic_pose(gesture: Gesture, wrist: Point = (0.50, 0.85)) -> list[Point]:
    poses = {
        Gesture.OPEN_PALM: {"thumb", "index", "middle", "ring", "pinky"},
        Gesture.FIST: set(),
        Gesture.POINT: {"index"},
        Gesture.THUMBS_UP: {"thumb"},
        Gesture.TWO_FINGER: {"index", "middle"},
        Gesture.PINCH: {"index", "middle", "ring", "pinky"},
    }
    if gesture not in poses:
        raise ValueError(f"no synthetic pose for {gesture}")
    return _pose(poses[gesture], pinch=(gesture is Gesture.PINCH), wrist=wrist)


# ---------------------------------------------------------------- devices

@dataclass
class Device:
    name: str
    room: str
    kind: str                      # fan / bulb / tv / generator / ac / pump
    power: bool = False
    level: int = 0                 # speed / brightness / volume / temp offset
    level_min: int = 0
    level_max: int = 5
    hazardous: bool = False        # needs confirm sequence before power change
    extra: dict = field(default_factory=dict)

    def describe(self) -> str:
        state = "ON" if self.power else "OFF"
        return f"{self.name} ({self.room}): {state}, level {self.level}/{self.level_max}"


class DeviceRegistry:
    def __init__(self) -> None:
        self.devices: dict[str, Device] = {}

    def add(self, device: Device) -> Device:
        self.devices[device.name] = device
        return device

    def get(self, name: str) -> Device:
        if name not in self.devices:
            raise KeyError(f"unknown device: {name!r} "
                           f"(have: {sorted(self.devices)})")
        return self.devices[name]

    def find_by_kind_room(self, kind: str, room: str | None = None) -> Device | None:
        for d in self.devices.values():
            if d.kind == kind and (room is None or d.room == room):
                return d
        # fall back to any device of that kind if the room doesn't match
        for d in self.devices.values():
            if d.kind == kind:
                return d
        return None


def default_home() -> DeviceRegistry:
    reg = DeviceRegistry()
    reg.add(Device("parlour_fan", "parlour", "fan", power=True, level=2, level_max=5))
    reg.add(Device("parlour_light", "parlour", "bulb", power=False, level=3, level_max=5))
    reg.add(Device("parlour_tv", "parlour", "tv", power=True, level=10, level_max=30,
                   extra={"channel": 4}))
    reg.add(Device("bedroom_ac", "bedroom", "ac", power=True, level=24,
                   level_min=16, level_max=30))
    reg.add(Device("generator", "yard", "generator", power=False, level=0,
                   level_max=1, hazardous=True))
    reg.add(Device("water_pump", "yard", "pump", power=False, level=0,
                   level_max=1, hazardous=True))
    return reg


# ---------------------------------------------------------------- controller

@dataclass
class Event:
    source: str        # "gesture" / "voice" / "safety"
    detail: str
    applied: bool


class Controller:
    """
    Gesture profile (custom program):
      open palm      -> parlour light on
      fist (hold)    -> parlour light off / power toggle target
      point          -> select/arm a hazardous device (starts confirm)
      thumbs up      -> confirm an armed hazardous action
      pinch          -> TV volume up
      two-finger swipe right/left -> TV channel up/down
    Safety: hazardous devices (generator, pump) never change power from a
    single gesture or voice command; they need point (arm) then thumbs-up
    (confirm), in that order.
    """

    def __init__(self, registry: DeviceRegistry) -> None:
        self.registry = registry
        self.log: list[Event] = []
        self.armed: str | None = None       # hazardous device awaiting confirm
        self._fist_streak = 0

    def _record(self, source: str, detail: str, applied: bool) -> Event:
        ev = Event(source, detail, applied)
        self.log.append(ev)
        return ev

    # -- low-level action with safety gate -------------------------------
    def apply_action(self, device_name: str, action: str,
                     source: str = "gesture", confirmed: bool = False) -> Event:
        dev = self.registry.get(device_name)
        if dev.hazardous and action in ("on", "off", "toggle") and not confirmed:
            return self._record(
                "safety",
                f"BLOCKED: {action} {dev.name} needs confirm sequence "
                f"(point to arm, then thumbs up)", False)
        if action == "on":
            dev.power = True
            if dev.level == 0 and dev.level_max > 1:
                dev.level = dev.level_min if dev.kind == "ac" else 1
        elif action == "off":
            dev.power = False
        elif action == "toggle":
            dev.power = not dev.power
        elif action == "level_up":
            dev.power = True
            dev.level = min(dev.level_max, dev.level + 1)
        elif action == "level_down":
            dev.level = max(dev.level_min, dev.level - 1)
        elif action == "channel_up":
            dev.extra["channel"] = dev.extra.get("channel", 1) + 1
        elif action == "channel_down":
            dev.extra["channel"] = max(1, dev.extra.get("channel", 1) - 1)
        else:
            return self._record(source, f"unknown action {action!r}", False)
        return self._record(source, f"{dev.name}: {action} -> {dev.describe()}", True)

    # -- gesture entry point ---------------------------------------------
    def handle_gesture(self, gesture: Gesture,
                       swipe: str | None = None,
                       target: str | None = None) -> Event:
        if gesture is not Gesture.FIST:
            self._fist_streak = 0
        if gesture is Gesture.OPEN_PALM:
            return self.apply_action("parlour_light", "on")
        if gesture is Gesture.FIST:
            self._fist_streak += 1
            if self._fist_streak >= 2:      # fist *hold* = power toggle
                self._fist_streak = 0
                return self.apply_action(target or "parlour_light", "toggle")
            return self._record("gesture", "fist seen (hold to toggle power)", False)
        if gesture is Gesture.PINCH:
            return self.apply_action("parlour_tv", "level_up")
        if gesture is Gesture.TWO_FINGER:
            if swipe == "right":
                return self.apply_action("parlour_tv", "channel_up")
            if swipe == "left":
                return self.apply_action("parlour_tv", "channel_down")
            return self._record("gesture", "two-finger pose, no swipe detected", False)
        if gesture is Gesture.POINT:
            dev_name = target or "water_pump"
            dev = self.registry.get(dev_name)
            if dev.hazardous:
                self.armed = dev_name
                return self._record(
                    "safety",
                    f"armed {dev_name}: show thumbs up to confirm power toggle",
                    False)
            return self._record("gesture", f"pointed at {dev_name} (selected)", False)
        if gesture is Gesture.THUMBS_UP:
            if self.armed:
                dev_name, self.armed = self.armed, None
                return self.apply_action(dev_name, "toggle",
                                         source="gesture", confirmed=True)
            return self._record("gesture", "thumbs up with nothing armed", False)
        return self._record("gesture", f"unmapped gesture {gesture.value}", False)

    def handle_frames(self, frames: list[list[Point]],
                      target: str | None = None) -> Event:
        """Classify the last frame; use wrist travel for swipe direction."""
        gesture = classify_gesture(frames[-1])
        return self.handle_gesture(gesture, swipe=swipe_direction(frames),
                                   target=target)


# ---------------------------------------------------------------- voice

# Pidgin/English vocabulary -> canonical tokens
_SYNONYMS = {
    "abeg": "", "please": "", "make": "", "you": "",
    "off": "off", "comot": "off", "kill": "off",
    "on": "on", "put": "on", "light": "bulb", "bulb": "bulb",
    "fan": "fan", "tv": "tv", "television": "tv",
    "ac": "ac", "aircon": "ac", "conditioner": "ac",
    "gen": "generator", "generator": "generator",
    "pump": "pump", "water": "pump",
    "reduce": "level_down", "lower": "level_down", "small": "level_down",
    "increase": "level_up", "raise": "level_up", "add": "level_up",
    "parlour": "parlour", "parlor": "parlour", "bedroom": "bedroom",
    "yard": "yard", "room": "bedroom",
}
_KINDS = {"fan", "bulb", "tv", "ac", "generator", "pump"}
_ACTIONS = {"on", "off", "level_up", "level_down"}
_ROOMS = {"parlour", "bedroom", "yard"}


@dataclass
class VoiceCommand:
    kind: str | None
    action: str | None
    room: str | None
    raw: str


def parse_voice(text: str) -> VoiceCommand:
    tokens = [t.strip(".,!?") for t in text.lower().split()]
    kind = action = room = None
    for tok in tokens:
        canon = _SYNONYMS.get(tok, tok)
        if canon in _KINDS and kind is None:
            kind = canon
        elif canon in _ACTIONS and action is None:
            action = canon
        elif canon in _ROOMS and room is None:
            room = canon
    # "on light for parlour": 'on' is the action, 'light' the device.
    # "light for parlour" with no verb defaults to turning on.
    if kind and action is None:
        action = "on"
    return VoiceCommand(kind=kind, action=action, room=room, raw=text)


def handle_voice(controller: Controller, text: str) -> Event:
    cmd = parse_voice(text)
    if cmd.kind is None or cmd.action is None:
        return controller._record(
            "voice", f"could not parse {text!r} (kind={cmd.kind}, action={cmd.action})",
            False)
    dev = controller.registry.find_by_kind_room(cmd.kind, cmd.room)
    if dev is None:
        return controller._record("voice", f"no {cmd.kind} device registered", False)
    return controller.apply_action(dev.name, cmd.action, source="voice")


# ---------------------------------------------------------------- demo

def main() -> None:
    registry = default_home()
    ctl = Controller(registry)

    print("ControlAnything-NG — simulated gesture + voice home control")
    print("Devices:")
    for d in registry.devices.values():
        print(f"  {d.describe()}{'  [hazardous: confirm required]' if d.hazardous else ''}")

    def show(ev: Event) -> None:
        print(f"  [{'OK ' if ev.applied else '---'}] ({ev.source}) {ev.detail}")

    print("\n1) Gestures (synthetic 21-point landmark frames):")
    for gesture in (Gesture.OPEN_PALM, Gesture.PINCH):
        frames = [synthetic_pose(gesture)]
        print(f"  frame classified as: {classify_gesture(frames[-1]).value}")
        show(ctl.handle_frames(frames))
    # two-finger swipe right: wrist travels across 3 frames
    swipe_frames = [synthetic_pose(Gesture.TWO_FINGER, wrist=(x, 0.85))
                    for x in (0.35, 0.45, 0.58)]
    print(f"  swipe direction: {swipe_direction(swipe_frames)}")
    show(ctl.handle_frames(swipe_frames))
    # fist hold = two consecutive fist frames -> toggle light back off
    show(ctl.handle_frames([synthetic_pose(Gesture.FIST)]))
    show(ctl.handle_frames([synthetic_pose(Gesture.FIST)]))

    print("\n2) Voice commands (English / Pidgin):")
    for text in ["off the fan", "abeg reduce AC", "on light for parlour"]:
        print(f"  heard: {text!r} -> {parse_voice(text)}")
        show(handle_voice(ctl, text))

    print("\n3) Safety: water pump needs a confirm sequence")
    show(handle_voice(ctl, "on the pump"))                    # blocked
    show(ctl.handle_frames([synthetic_pose(Gesture.POINT)], target="water_pump"))
    show(ctl.handle_frames([synthetic_pose(Gesture.THUMBS_UP)]))  # confirmed

    print("\nFinal device states:")
    for d in registry.devices.values():
        extra = f", channel {d.extra['channel']}" if "channel" in d.extra else ""
        print(f"  {d.describe()}{extra}")
    applied = sum(1 for e in ctl.log if e.applied)
    blocked = sum(1 for e in ctl.log if e.source == "safety" and not e.applied
                  and "BLOCKED" in e.detail)
    print(f"\nEvent log: {len(ctl.log)} events, {applied} applied, {blocked} blocked for safety.")
    print("Note: simulated devices + synthetic landmarks; no real hardware yet.")


if __name__ == "__main__":
    main()
