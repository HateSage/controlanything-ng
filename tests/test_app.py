import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import (  # noqa: E402
    Controller, Gesture, classify_gesture, default_home, handle_voice,
    parse_voice, swipe_direction, synthetic_pose,
)


class TestGestureRecognition(unittest.TestCase):
    def test_each_synthetic_pose_classifies_as_itself(self):
        for gesture in (Gesture.OPEN_PALM, Gesture.FIST, Gesture.POINT,
                        Gesture.PINCH, Gesture.THUMBS_UP, Gesture.TWO_FINGER):
            with self.subTest(gesture=gesture):
                self.assertEqual(classify_gesture(synthetic_pose(gesture)), gesture)

    def test_wrong_landmark_count_raises(self):
        with self.assertRaises(ValueError):
            classify_gesture([(0.0, 0.0)] * 10)

    def test_swipe_direction(self):
        right = [synthetic_pose(Gesture.TWO_FINGER, wrist=(x, 0.85))
                 for x in (0.3, 0.45, 0.6)]
        left = list(reversed(right))
        still = [synthetic_pose(Gesture.TWO_FINGER)] * 3
        self.assertEqual(swipe_direction(right), "right")
        self.assertEqual(swipe_direction(left), "left")
        self.assertIsNone(swipe_direction(still))


class TestController(unittest.TestCase):
    def setUp(self):
        self.registry = default_home()
        self.ctl = Controller(self.registry)

    def test_open_palm_turns_light_on_fist_hold_toggles_off(self):
        self.ctl.handle_frames([synthetic_pose(Gesture.OPEN_PALM)])
        self.assertTrue(self.registry.get("parlour_light").power)
        self.ctl.handle_frames([synthetic_pose(Gesture.FIST)])   # first fist: no-op
        self.assertTrue(self.registry.get("parlour_light").power)
        self.ctl.handle_frames([synthetic_pose(Gesture.FIST)])   # hold: toggle
        self.assertFalse(self.registry.get("parlour_light").power)

    def test_pinch_and_swipe_control_tv(self):
        tv = self.registry.get("parlour_tv")
        vol, chan = tv.level, tv.extra["channel"]
        self.ctl.handle_frames([synthetic_pose(Gesture.PINCH)])
        self.assertEqual(tv.level, vol + 1)
        frames = [synthetic_pose(Gesture.TWO_FINGER, wrist=(x, 0.85))
                  for x in (0.3, 0.45, 0.6)]
        self.ctl.handle_frames(frames)
        self.assertEqual(tv.extra["channel"], chan + 1)

    def test_hazardous_device_blocked_without_confirm(self):
        ev = handle_voice(self.ctl, "on the pump")
        self.assertFalse(ev.applied)
        self.assertIn("BLOCKED", ev.detail)
        self.assertFalse(self.registry.get("water_pump").power)

    def test_confirm_sequence_starts_pump(self):
        self.ctl.handle_frames([synthetic_pose(Gesture.POINT)], target="water_pump")
        ev = self.ctl.handle_frames([synthetic_pose(Gesture.THUMBS_UP)])
        self.assertTrue(ev.applied)
        self.assertTrue(self.registry.get("water_pump").power)

    def test_thumbs_up_without_arming_does_nothing(self):
        ev = self.ctl.handle_frames([synthetic_pose(Gesture.THUMBS_UP)])
        self.assertFalse(ev.applied)
        self.assertFalse(self.registry.get("water_pump").power)


class TestVoiceParser(unittest.TestCase):
    def test_english_and_pidgin_commands(self):
        cmd = parse_voice("off the fan")
        self.assertEqual((cmd.kind, cmd.action), ("fan", "off"))
        cmd = parse_voice("abeg reduce AC")
        self.assertEqual((cmd.kind, cmd.action), ("ac", "level_down"))
        cmd = parse_voice("on light for parlour")
        self.assertEqual((cmd.kind, cmd.action, cmd.room), ("bulb", "on", "parlour"))

    def test_voice_drives_devices(self):
        registry = default_home()
        ctl = Controller(registry)
        handle_voice(ctl, "off the fan")
        self.assertFalse(registry.get("parlour_fan").power)
        ac_before = registry.get("bedroom_ac").level
        handle_voice(ctl, "abeg reduce AC")
        self.assertEqual(registry.get("bedroom_ac").level, ac_before - 1)
        handle_voice(ctl, "on light for parlour")
        self.assertTrue(registry.get("parlour_light").power)

    def test_unparseable_command_is_logged_not_applied(self):
        ctl = Controller(default_home())
        ev = handle_voice(ctl, "how body today")
        self.assertFalse(ev.applied)
        self.assertEqual(ctl.log[-1], ev)


if __name__ == "__main__":
    unittest.main()
