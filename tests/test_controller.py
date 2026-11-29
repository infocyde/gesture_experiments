import unittest

from config import DEFAULT_MAPPINGS
from controller import GestureController, Observation


def hold(controller, gesture, start, end, step=0.03, x=0.5, hand="Right"):
    outcomes = []
    now = start
    while now <= end + 1e-9:
        outcomes += controller.observe(Observation(gesture, (x, 0.5), hand), now)
        now += step
    return outcomes


class ControllerTests(unittest.TestCase):
    def test_effects_run_while_actions_are_off(self):
        controller = GestureController(DEFAULT_MAPPINGS)
        outcomes = hold(controller, "fist", 0.0, 1.0)
        self.assertEqual([(o.trigger, o.action.id, o.run) for o in outcomes],
                         [("fist", "effect:fire_on", True)])

    def test_key_actions_are_blocked_until_actions_are_on(self):
        controller = GestureController(DEFAULT_MAPPINGS)
        (blocked,) = hold(controller, "peace", 0.0, 1.0)
        self.assertFalse(blocked.run)
        self.assertIn("Turn on actions", blocked.message)

        controller.armed = True
        hold(controller, None, 1.03, 1.5)
        (allowed,) = hold(controller, "peace", 1.53, 2.5)
        self.assertTrue(allowed.run)
        self.assertEqual(allowed.action.id, "keys:ctrl+shift+m")

    def test_browser_actions_need_actions_on(self):
        controller = GestureController({**DEFAULT_MAPPINGS, "thumbs_up": "browser:open"})
        (outcome,) = hold(controller, "thumbs_up", 0.0, 1.0)
        self.assertFalse(outcome.run)

    def test_destructive_actions_need_a_long_hold(self):
        controller = GestureController(
            {**DEFAULT_MAPPINGS, "thumbs_down": "browser:kill"}, armed=True
        )
        self.assertEqual(hold(controller, "thumbs_down", 0.0, 1.4), [])
        (outcome,) = hold(controller, "thumbs_down", 1.43, 2.0)
        self.assertTrue(outcome.run)
        self.assertEqual(outcome.action.id, "browser:kill")

    def test_each_gesture_triggers_exactly_one_action(self):
        controller = GestureController(DEFAULT_MAPPINGS, armed=True)
        outcomes = hold(controller, "thumbs_up", 0.0, 1.0)
        self.assertEqual([o.action.id for o in outcomes], ["browser:open"])

    def test_default_thumbs_open_and_close_browsers_once_actions_are_on(self):
        controller = GestureController(DEFAULT_MAPPINGS, armed=True)
        (opened,) = hold(controller, "thumbs_up", 0.0, 1.0)
        hold(controller, None, 1.03, 2.5)
        (closed,) = hold(controller, "thumbs_down", 2.53, 4.2)
        self.assertEqual((opened.action.id, opened.run), ("browser:open", True))
        self.assertEqual((closed.action.id, closed.run), ("browser:close", True))

    def test_cooldown_between_armed_actions(self):
        controller = GestureController(DEFAULT_MAPPINGS, armed=True)
        hold(controller, "peace", 0.0, 0.65)
        hold(controller, None, 0.68, 0.9)
        # A different gesture 0.3 s after the last action is still in cooldown.
        (outcome,) = hold(controller, "point", 0.93, 1.6)
        self.assertFalse(outcome.run)
        self.assertIn("wait a moment", outcome.message)

    def test_wave_from_one_hand_shakes_preview(self):
        controller = GestureController(DEFAULT_MAPPINGS)
        outcomes = []
        for step, x in enumerate((0.5, 0.25, 0.75, 0.25)):
            outcomes += controller.observe(Observation(None, (x, 0.5), "Right"), step * 0.2)
        self.assertEqual([o.trigger for o in outcomes], ["wave"])

    def test_switching_hands_resets_wave_tracking(self):
        controller = GestureController(DEFAULT_MAPPINGS)
        outcomes = []
        for step, (x, hand) in enumerate(
            ((0.5, "Right"), (0.25, "Left"), (0.75, "Right"), (0.25, "Left"))
        ):
            outcomes += controller.observe(Observation(None, (x, 0.5), hand), step * 0.2)
        self.assertEqual(outcomes, [])

    def test_waving_an_open_palm_does_not_also_hold_it(self):
        controller = GestureController(DEFAULT_MAPPINGS)
        outcomes = []
        for step in range(50):
            x = 0.25 + 0.5 * ((step // 8) % 2)
            outcomes += controller.observe(Observation("open_palm", (x, 0.5), "Right"), step * 0.03)
        self.assertEqual({o.trigger for o in outcomes}, {"wave"})

    def test_wave_cannot_trigger_destructive_actions(self):
        controller = GestureController({**DEFAULT_MAPPINGS, "wave": "browser:kill"}, armed=True)
        self.assertEqual(controller.action_for("wave").id, "none")


if __name__ == "__main__":
    unittest.main()
