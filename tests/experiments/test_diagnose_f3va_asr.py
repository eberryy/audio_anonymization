import json
import unittest
from unittest.mock import Mock

from diagnose_f3va_asr import json_safe, replay_state


class ReplayTests(unittest.TestCase):
    def test_fresh_control_clones_initial_weights_and_never_loads_failed_weights(self):
        model, tensor, snapshot = Mock(), Mock(), object()
        model.state_dict.return_value = {"weight": tensor}
        tensor.detach.return_value.cpu.return_value.clone.return_value = snapshot
        result = replay_state(model, {"weight": "failed"}, fresh=True)
        self.assertIs(result["weight"], snapshot)
        model.load_state_dict.assert_not_called()

    def test_saved_control_loads_exact_checkpoint_strictly(self):
        model, state = Mock(), {"weight": "saved"}
        self.assertIs(replay_state(model, state, fresh=False), state)
        model.load_state_dict.assert_called_once_with(state, strict=True)

    def test_nonfinite_results_remain_valid_json(self):
        result = json.loads(json.dumps(json_safe({"x": [float("inf"), float("nan"), 1.0]}), allow_nan=False))
        self.assertEqual(result, {"x": ["inf", "nan", 1.0]})


if __name__ == "__main__":
    unittest.main()
