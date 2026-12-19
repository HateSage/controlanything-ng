# ControlAnything-NG

Turn physical objects and home devices into gesture- and voice-controlled
interfaces. This prototype runs the full control loop — hand-landmark
gesture recognition, a customisable gesture-to-action mapping with safety
rules, an English/Pidgin voice-command parser, and a device registry —
against simulated Nigerian-home devices, in pure Python (standard library
only, fully offline, no API keys).

## What it does

- **Gesture recognizer** — classifies 21-point hand-landmark frames by
  finger-extension geometry (fingertip vs. joint distance from the wrist,
  so it is scale-free): open palm, fist, point, pinch, thumbs up, and a
  two-finger pose whose swipe direction (left/right/up/down) comes from
  wrist movement across frames. Synthetic pose generators are included so
  the whole system runs without a camera.
- **Device registry** — simulated fan, parlour light, TV (volume +
  channel), bedroom AC (temperature level), generator changeover
  indicator, and water pump, each with power state, level bounds, room,
  and allowed actions.
- **Gesture profiles (custom programs)** — the default mapping: open palm
  turns the parlour light on, fist-hold toggles power, pinch raises TV
  volume, two-finger swipe changes channel.
- **Safety rules** — hazardous devices (generator, water pump) never
  change power from a single gesture or voice command. They require a
  confirm sequence: point to arm the device, then thumbs up to confirm.
  Blocked attempts are recorded in the event log.
- **Voice parser** — English and Pidgin commands such as `off the fan`,
  `abeg reduce AC`, and `on light for parlour` are parsed into
  device + action + room and routed through the same safety gate.
- **Event log** — every gesture, voice command, and safety decision is
  logged with whether it was applied.

## Run it

```bash
python3 app.py
python3 -m unittest discover tests -v
```

The demo runs a scripted sequence: gestures controlling the light and TV,
Pidgin voice commands for the fan, AC, and light, one blocked unsafe
action (starting the water pump without confirmation), and then the same
action completed through the point → thumbs-up confirm sequence.

## Scope and limitations

- **Simulated devices and synthetic landmark frames.** There is no real
  Bluetooth, USB, infrared, relay, or camera integration yet, and no
  speech recognition — voice input is text.
- The architecture is built so hardware drivers plug in at two seams: a
  landmark source that yields 21-point frames (e.g. a camera hand-tracking
  model) feeding `Controller.handle_frames`, and device drivers behind
  `DeviceRegistry` / `Controller.apply_action` that translate applied
  actions into real hardware commands. The safety gate sits in
  `apply_action`, so no input path can bypass it.
- Gesture classification is geometric heuristics, not a trained model;
  real camera landmarks will be noisier and may need smoothing/debounce
  tuning. The voice parser covers a small vocabulary, not free speech.
