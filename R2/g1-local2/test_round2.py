"""Round 2 loader and reader regression tests. Sensors are synthetic, SDK transport disabled."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reader
import street_policy as r2

class Clock:
    now = 0.
    def monotonic(self):
        return self.now
    def sleep(self, dt):
        self.now += dt


class RoundTwo(unittest.TestCase):
    def setUp(self):
        self.no_dds = patch.object(reader.sdk, "ChannelFactoryInitialize", side_effect=AssertionError("DDS"))
        self.no_dds.start()
        self.addCleanup(self.no_dds.stop)
        self.p = r2.Policy(r2.PACKAGE)
        self.tick = 0
        self.state = Mock(get=self.sample)

    def sample(self, neutral):
        self.assertTrue(neutral)
        self.tick += 1
        return self.tick, 0., np.zeros(3), np.array([1.,0.,0.,0.]), self.p.entry.copy(), np.zeros(23)

    def test_dry_frames(self):
        clock = Clock()
        reader.dry(self.state, self.p, clock)
        self.assertEqual((self.tick, self.p.tick, clock.now), (1360, 1360, 34.))
        self.assertEqual(tuple(self.p.motors), reader.sdk.SLOTS)

    def test_packet_guard(self):
        audit = reader.PacketAudit(self.p)
        with self.assertRaisesRegex(RuntimeError, "Invalid motor target"):
            audit.verify(self.p.lim[:, 1] + 1.)
        audit.packet.motor_cmd[0].kp += 1.
        with self.assertRaisesRegex(RuntimeError, "serialization"):
            audit.verify(self.p.entry)
        self.p.motors.reverse()
        with self.assertRaisesRegex(RuntimeError, "joint order"):
            reader.PacketAudit(self.p)

    def test_unused_slot_and_torque(self):
        for slot, field in ((13, "kp"), (22, "tau"), (0, "dq")):
            with self.subTest(slot=slot, field=field):
                audit = reader.PacketAudit(self.p)
                setattr(audit.packet.motor_cmd[slot], field, 1.)
                with self.assertRaisesRegex(RuntimeError, "command fields"):
                    audit.verify(self.p.entry)

    def test_sensor_guards(self):
        # Construct a synthetic LowState without opening a subscriber.
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        with patch.object(reader.sdk, "ChannelSubscriber"):
            state = reader.sdk.State()
        msg = unitree_hg_msg_dds__LowState_()
        msg.tick = 1
        msg.mode_machine = 4
        msg.crc = state.crc.Crc(msg) ^ 1
        state.receive(msg)
        with self.assertRaisesRegex(RuntimeError, "sensor CRC"):
            state.get()
        msg.tick = 2
        msg.wireless_remote[2] = 8
        state.receive(msg)
        msg.wireless_remote[2] = 0
        with self.assertRaisesRegex(RuntimeError, "Select"):
            state.get()

    def test_deadline(self):
        clock = Clock()
        def slow(neutral):
            clock.now += .026
            return self.sample(neutral)
        with self.assertRaisesRegex(RuntimeError, "deadline at frame 1"):
            reader.dry(Mock(get=slow), self.p, clock)

    def test_stale_frames(self):
        sample = self.sample(True)
        with self.assertRaisesRegex(RuntimeError, "Repeated"):
            reader.dry(Mock(get=Mock(return_value=sample)), self.p, Clock())

    def test_wrong_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'interface.json').write_text('{}')
            (path/'policy.onnx').write_bytes(b'bad model')
            with self.assertRaisesRegex(ValueError, "Temple R2 VM-I"):
                r2.Policy(path)
            (path/'policy.onnx').write_bytes((r2.PACKAGE / 'policy.onnx').read_bytes())
            with self.assertRaisesRegex(ValueError, "interface mismatch"):
                r2.Policy(path)

    @patch.object(reader, "LocoClient")
    def test_read_only_status(self, loco):
        loco.return_value.GetFsmId.return_value = (0, 500)
        with patch.object(reader.sdk, "MotionSwitcherClient") as client:
            client.return_value.CheckMode.return_value = (0, {"name": "ai"})
            reader.status(self.state)
            self.assertEqual([call[0] for call in client.return_value.method_calls],
                             ["SetTimeout", "Init", "CheckMode", "CheckMode"])
            self.assertEqual([c[0] for c in loco.return_value.method_calls],
                             ["SetTimeout", "Init", "GetFsmId"])
            loco.return_value.GetFsmId.side_effect = [(0, 1), (0, 500)]
            with patch.object(reader.sdk, "settled"), self.assertRaisesRegex(RuntimeError, "changed"):
                reader.status(self.state)
            client.return_value.CheckMode.return_value = (3102, None)
            with self.assertRaisesRegex(RuntimeError, "3102"):
                reader.status(self.state)

    @patch.object(reader, "LocoClient")
    @patch.object(reader.sdk, "MotionSwitcherClient")
    def test_preflight_rejects_no_owner(self, owner, loco):
        owner.return_value.CheckMode.return_value = (0, {"name": ""})
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            reader.preflight(self.state)
        loco.assert_not_called()
        owner.return_value.ReleaseMode.assert_not_called()

    @patch.object(reader.sdk, "ChannelSubscriber")
    @patch.object(reader.sdk, "MotionSwitcherClient")
    @patch.object(reader, "LocoClient")
    def test_preflight(self, client, owner, subscriber):
        owner.return_value.CheckMode.return_value = (0, {"name": "ai"})
        loco = client.return_value
        loco.GetFsmId.return_value = (0, 500)
        loco._Call.return_value = (0, '{"data":0}')
        with patch.object(reader.sdk, "settled") as settled, patch.object(reader.threading.Event, "wait", return_value=False):
            reader.preflight(self.state)
            settled.assert_called_once_with(self.state, straight=True)
            subscriber.assert_called_once_with("rt/user_lowcmd", reader.sdk.LowCmd_)
            subscriber.return_value.Close.assert_called_once()
            self.assertEqual([c[0] for c in loco.method_calls],
                             ["SetTimeout", "Init"] + ["GetFsmId", "_Call", "_Call"]*2)
            self.assertEqual([c.args[0] for c in loco._Call.call_args_list], [7002, 7003]*2)
            loco.GetFsmId.return_value = (0, 1)
            with self.assertRaisesRegex(RuntimeError, "FSM 500"):
                reader.preflight(self.state)
            loco.GetFsmId.return_value = (0, 500)
            loco._Call.return_value = (7301, "")
            with self.assertRaisesRegex(RuntimeError, "7301"):
                reader.preflight(self.state)
            loco._Call.return_value = (0, '{"data":0}')
            owner.return_value.CheckMode.side_effect = [(0, {"name": "ai"}), (0, {"name": ""})]
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                reader.preflight(self.state)
            owner.return_value.CheckMode.side_effect = None
            subscriber.return_value.Init.side_effect = lambda callback, depth: callback(None)
            with self.assertRaisesRegex(RuntimeError, "Competing"):
                reader.preflight(self.state)
        owner.return_value.ReleaseMode.assert_not_called()

    def test_no_motion_in_reader(self):
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            reader.main("dance")

if __name__ == '__main__':
    unittest.main(verbosity=2)
