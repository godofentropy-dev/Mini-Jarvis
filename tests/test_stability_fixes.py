import json
import os
import tempfile
import unittest
from datetime import date
from itertools import islice

import numpy as np


from jobs import DocIndex
from self_healing_agent import SelfHealingAgent
from code_executor import solve as solve_generated_code
from download_agent import _validate_public_download_url
from calendar_agent import _iter_rule
from safe_pickle import atomic_bytes_write, atomic_json_write, atomic_text_write, load_numpy_pickle
from screen_agent import risk_reason as screen_risk_reason
from phone_screen_agent import execute as execute_phone_action, risk_reason as phone_risk_reason
from voice_activation_agent import VoiceRecognitionAgent
from jarvis_ui import _recv_exact, claim_instance
from plugin_manager import PluginManager
import planner_agent


class UnsafePicklePayload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return exec, (f"open({self.marker!r}, 'w', encoding='utf-8').write('ran')",)



class DocIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.temp_dir.name, "documents")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_atomic_snapshot_round_trip(self):
        index = DocIndex(self.base)
        index.items = [{"src": "notes.txt", "text": "physics notes"}]
        index.vecs = np.asarray([[0.1, 0.2, 0.3]], dtype=np.float32)

        index.save()
        loaded = DocIndex(self.base)

        self.assertEqual(loaded.items, index.items)
        np.testing.assert_allclose(loaded.vecs, index.vecs)
        self.assertTrue(os.path.isfile(self.base + ".npz"))

    def test_corrupt_snapshot_recovers_legacy_pair(self):
        with open(self.base + ".npz", "wb") as stream:
            stream.write(b"not a zip archive")
        legacy_items = [{"src": "legacy.txt", "text": "older index"}]
        with open(self.base + ".json", "w", encoding="utf-8") as stream:
            json.dump(legacy_items, stream)
        np.save(self.base + ".npy", np.asarray([[1.0, 0.0]], dtype=np.float32))

        loaded = DocIndex(self.base)

        self.assertEqual(loaded.items, legacy_items)
        np.testing.assert_allclose(loaded.vecs, [[1.0, 0.0]])

    def test_add_rejects_dimension_mismatch_without_losing_existing_source(self):
        index = DocIndex(self.base)
        index.items = [{"src": "old.txt", "text": "keep me"}]
        index.vecs = np.asarray([[1.0, 0.0]], dtype=np.float32)

        added = index.add("new.txt", ["new content"], [[0.1, 0.2, 0.3]])

        self.assertEqual(added, 0)
        self.assertEqual(index.items, [{"src": "old.txt", "text": "keep me"}])
        np.testing.assert_allclose(index.vecs, [[1.0, 0.0]])

    def test_search_rejects_wrong_vector_dimensions(self):
        index = DocIndex(self.base)
        index.items = [{"src": "old.txt", "text": "keep me"}]
        index.vecs = np.asarray([[1.0, 0.0]], dtype=np.float32)

        self.assertEqual(index.search([1.0, 0.0, 0.0]), [])

    def test_mismatched_legacy_pair_starts_empty(self):
        with open(self.base + ".json", "w", encoding="utf-8") as stream:
            json.dump([{"src": "orphan.txt", "text": "no matching vector"}], stream)
        np.save(self.base + ".npy", np.zeros((0, 2), dtype=np.float32))

        loaded = DocIndex(self.base)

        self.assertEqual(loaded.items, [])
        self.assertEqual(loaded.vecs.shape, (0, 1))


class SafePickleTests(unittest.TestCase):
    def test_atomic_json_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "profile.json")
            expected = {"features": [0.1, 0.2], "lock": True}

            atomic_json_write(path, expected)

            with open(path, "r", encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), expected)

    def test_atomic_text_and_binary_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            text_path = os.path.join(directory, "note.txt")
            bytes_path = os.path.join(directory, "secret.bin")

            atomic_text_write(text_path, "Jarvis state")
            atomic_bytes_write(bytes_path, b"encrypted")

            with open(text_path, "r", encoding="utf-8") as stream:
                self.assertEqual(stream.read(), "Jarvis state")
            with open(bytes_path, "rb") as stream:
                self.assertEqual(stream.read(), b"encrypted")

    def test_numpy_pickle_round_trip_remains_supported(self):
        import pickle

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "profile.pkl")
            expected = {"features": np.asarray([0.1, 0.2], dtype=np.float32), "lock": True}
            with open(path, "wb") as stream:
                pickle.dump(expected, stream)

            actual = load_numpy_pickle(path, max_bytes=100_000)

            self.assertTrue(actual["lock"])
            np.testing.assert_allclose(actual["features"], expected["features"])

    def test_untrusted_global_is_rejected(self):
        import pickle

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "untrusted.pkl")
            with open(path, "wb") as stream:
                pickle.dump(UnsafePicklePayload(os.path.join(directory, "executed.txt")), stream)

            with self.assertRaises(pickle.UnpicklingError):
                load_numpy_pickle(path, max_bytes=100_000)
            self.assertFalse(os.path.exists(os.path.join(directory, "executed.txt")))


class DownloadSafetyTests(unittest.TestCase):
    def test_local_and_private_pdf_urls_are_rejected(self):
        for url in ("http://localhost/file.pdf", "http://127.0.0.1/file.pdf",
                    "http://192.168.1.10/file.pdf", "http://10.0.0.1/file.pdf"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _validate_public_download_url(url)

    def test_domain_resolving_to_private_address_is_rejected(self):
        from unittest.mock import patch

        result = (None, None, None, None, ("10.0.0.8", 0))
        with patch("download_agent.socket.getaddrinfo", return_value=[result]):
            with self.assertRaises(ValueError):
                _validate_public_download_url("https://private.example/file.pdf")


class CalendarYearlyRecurrenceTests(unittest.TestCase):
    def test_yearly_by_monthday_without_bymonth_expands_all_months(self):
        starts = list(islice(_iter_rule(date(2025, 1, 1), {"FREQ": "YEARLY", "BYMONTHDAY": [1]}), 4))
        self.assertEqual(starts[:4], [date(2025, 1, 1), date(2025, 2, 1),
                                      date(2025, 3, 1), date(2025, 4, 1)])

    def test_yearly_byday_without_bymonth_expands_across_the_year(self):
        starts = list(islice(_iter_rule(date(2025, 1, 1), {"FREQ": "YEARLY", "BYDAY": [(None, 0)]}), 5))
        self.assertEqual(starts[:5], [date(2025, 1, 6), date(2025, 1, 13),
                                      date(2025, 1, 20), date(2025, 1, 27),
                                      date(2025, 2, 3)])

    def test_last_weekday_of_year_uses_the_year_not_the_start_month(self):
        starts = list(islice(_iter_rule(date(2025, 1, 1), {"FREQ": "YEARLY", "BYDAY": [(-1, 0)]}), 1))
        self.assertEqual(starts[0], date(2025, 12, 29))


    def test_yearly_bysetpos_selects_from_the_whole_year(self):
        starts = list(islice(_iter_rule(
            date(2025, 1, 1),
            {"FREQ": "YEARLY", "BYMONTHDAY": [1], "BYSETPOS": [1, -1]},
        ), 2))
        self.assertEqual(starts, [date(2025, 1, 1), date(2025, 12, 1)])


class PlannerCodeApprovalTests(unittest.TestCase):
    def test_planner_hides_python_tool_without_approval(self):
        self.assertNotIn('"run_python"', planner_agent._tool_list(allow_code=False))
        self.assertIn('"run_python"', planner_agent._tool_list(allow_code=True))

    def test_planner_python_tool_refuses_without_context_approval(self):
        with self.assertRaisesRegex(RuntimeError, "not approved"):
            planner_agent._run_python("print('no')", {"goal": "summarize a topic"})


class PluginLoadSafetyTests(unittest.TestCase):
    def test_top_level_executable_code_is_rejected_before_import(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as plugin_dir:
            marker = os.path.join(plugin_dir, "executed.txt")
            path = os.path.join(plugin_dir, "unsafe_plugin.py")
            source = (
                "import re\n"
                f"open({marker!r}, 'w', encoding='utf-8').write('ran')\n"
                "META = {'name': 'unsafe', 'triggers': ['unsafe']}\n"
                "def run(ctx, command, match):\n    return 'unsafe'\n"
            )
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(source)
            with patch("plugin_manager.PLUGIN_DIR", plugin_dir):
                manager = PluginManager({})
                ok, reason = manager.load_one(path)

            self.assertFalse(ok)
            self.assertIn("unsupported top-level statement", reason)
            self.assertFalse(os.path.exists(marker))

    def test_plugin_data_path_cannot_escape_storage_root(self):
        from unittest.mock import patch
        from plugin_manager import Plugin, PluginContext

        with tempfile.TemporaryDirectory() as directory:
            plugin = Plugin("../../outside", "", [], set(), None, "")
            context = PluginContext(plugin, {})
            with patch("plugin_manager.DATA_DIR", directory):
                path = context.data_path("notes.txt")

            root = os.path.realpath(directory)
            actual = os.path.realpath(path)
            self.assertEqual(os.path.commonpath([root, actual]), root)
            self.assertEqual(os.path.basename(os.path.dirname(actual)), "outside")

    def test_existing_phone_notifications_plugin_is_allowed(self):
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "plugins", "phone_notifications.py")
        valid, reason = __import__("plugin_manager")._validate_plugin_source(path)
        self.assertTrue(valid, reason)


class SingleInstanceTests(unittest.TestCase):
    def test_fixed_size_receive_handles_partial_tcp_reads(self):
        class PartialSocket:
            def __init__(self):
                self.parts = [b"JAR", b"VIS_", b"ACK"]

            def recv(self, size):
                return self.parts.pop(0)[:size] if self.parts else b""

        self.assertEqual(_recv_exact(PartialSocket(), 10), b"JARVIS_ACK")

    def test_bind_conflict_without_jarvis_listener_is_not_silently_accepted(self):
        from unittest.mock import patch

        with patch("jarvis_ui.socket.socket") as socket_factory, patch(
                "jarvis_ui.socket.create_connection", side_effect=ConnectionRefusedError):
            fake_socket = socket_factory.return_value
            fake_socket.bind.side_effect = OSError("address already in use")

            with self.assertRaisesRegex(RuntimeError, "no running Jarvis instance"):
                claim_instance(lambda: None)

            fake_socket.close.assert_called_once()


class CodeExecutionSafetyTests(unittest.TestCase):
    def test_execution_is_refused_without_explicit_approval(self):
        result = solve_generated_code("print('hello')")

        self.assertFalse(result.ok)
        self.assertEqual(result.attempts, 0)
        self.assertIn("no code was run", result.stderr)


class VoiceLockTests(unittest.TestCase):
    def test_corrupt_current_profile_does_not_fall_back_and_disable_lock(self):
        import tempfile
        from unittest.mock import patch
        import voice_activation_agent as voice_module

        with tempfile.TemporaryDirectory() as folder:
            current = os.path.join(folder, "known_voice.json")
            legacy = os.path.join(folder, "known_voice.pkl")
            with open(current, "w", encoding="utf-8") as stream:
                stream.write("{broken json")
            with open(legacy, "wb") as stream:
                stream.write(b"legacy placeholder")

            with patch.object(voice_module, "VOICE_PROFILE_FILE", current), \
                 patch.object(voice_module, "LEGACY_VOICE_PROFILE_FILE", legacy), \
                 patch.object(voice_module, "load_numpy_pickle", return_value={"features": None, "lock": False}):
                agent = VoiceRecognitionAgent()

        self.assertTrue(agent.lock_active)
        self.assertFalse(agent.has_voice)

    def test_enabled_lock_rejects_when_model_is_unavailable(self):
        agent = VoiceRecognitionAgent()
        agent._lock_on = True
        agent.known_features = np.ones(256, dtype=np.float32)
        agent._avail = False

        accepted, score, note = agent.check(np.zeros(16000, dtype=np.float32))

        self.assertFalse(accepted)
        self.assertIsNone(score)
        self.assertIn("rejected", note)


class PhoneLockStateTests(unittest.TestCase):
    def test_lock_state_reports_unknown_when_adb_cannot_read_status(self):
        from phone_agent import Phone

        phone = Phone()
        phone._run = lambda *args, **kwargs: (1, "device offline")
        self.assertIsNone(phone._lock_state())

    def test_lock_state_reports_unlocked_only_from_explicit_status(self):
        from phone_agent import Phone

        phone = Phone()
        outputs = iter([
            (0, "mShowingLockscreen=false"),
            (0, "mShowingLockscreen=false"),
        ])
        phone._run = lambda *args, **kwargs: next(outputs)
        self.assertIs(phone._lock_state(), False)

    def test_unlock_wait_does_not_claim_already_unlocked_when_adb_is_offline(self):
        from phone_agent import Phone
        from unittest.mock import patch

        phone = Phone()
        phone._run = lambda *args, **kwargs: (1, "device offline")
        with patch("phone_agent.time.sleep"):
            result = phone.unlock_wait()
        self.assertIn("couldn't wake your phone", result)

    def test_unlock_wait_stops_when_lock_state_is_unknown(self):
        from phone_agent import Phone
        from unittest.mock import patch

        phone = Phone()
        calls = iter([
            (0, "wake sent"),
            (1, "device offline"),
            (1, "device offline"),
        ])
        phone._run = lambda *args, **kwargs: next(calls)
        with patch("phone_agent.time.sleep"):
            result = phone.unlock_wait()
        self.assertIn("couldn't verify", result)


class PhoneScreenDumpTests(unittest.TestCase):
    def test_phone_screen_stops_when_wake_command_fails(self):
        from phone_screen_agent import run_task
        from unittest.mock import patch

        class Phone:
            def _run(self, *args, **kwargs):
                return 1, "device offline"

            def is_locked(self):
                return False

        with patch("phone_screen_agent._dump") as dump, patch("phone_screen_agent.time.sleep"):
            result = run_task(Phone(), "open the camera", say=lambda _: None)

        self.assertIn("couldn't wake your phone", result)
        dump.assert_not_called()

    def test_phone_screen_stops_when_lock_state_is_unknown(self):
        from phone_screen_agent import run_task
        from unittest.mock import patch

        class Phone:
            def _run(self, *args, **kwargs):
                return 0, "wake sent"

            def _lock_state(self):
                return None

        with patch("phone_screen_agent.time.sleep"):
            result = run_task(Phone(), "open the camera", say=lambda _: None)

        self.assertIn("couldn't verify whether your phone is locked", result)

    def test_unreadable_screen_stops_before_asking_model_for_an_action(self):
        from phone_screen_agent import run_task
        from unittest.mock import patch

        class Phone:
            def _run(self, *args, **kwargs):
                return 0, ""

            def is_locked(self):
                return False

        with patch("phone_screen_agent._dump", return_value=""), \
             patch("phone_screen_agent.decide") as decide, \
             patch("phone_screen_agent.time.sleep"):
            result = run_task(Phone(), "open the camera", say=lambda _: None)

        self.assertIn("couldn't read your phone screen", result)
        decide.assert_not_called()

    def test_failed_ui_dump_never_reads_a_stale_xml_file(self):
        from phone_screen_agent import _dump

        class Phone:
            def __init__(self):
                self.calls = []

            def _run(self, *args, **kwargs):
                self.calls.append(args)
                if args[:2] == ("shell", "uiautomator dump /sdcard/jv_ui.xml"):
                    return 1, "dump failed"
                return 0, b"<?xml version='1.0'?><hierarchy/>"

        phone = Phone()
        from unittest.mock import patch
        with patch("phone_screen_agent.time.sleep"):
            self.assertEqual(_dump(phone), "")

        self.assertEqual(len(phone.calls), 3)
        self.assertTrue(all(call[0] == "shell" for call in phone.calls))

    def test_successful_ui_dump_reads_the_fresh_xml(self):
        from phone_screen_agent import _dump

        class Phone:
            def _run(self, *args, **kwargs):
                if args[:2] == ("shell", "uiautomator dump /sdcard/jv_ui.xml"):
                    return 0, "UI hierchary dumped"
                return 0, b"<?xml version='1.0'?><hierarchy/>"

        self.assertIn("<hierarchy/>", _dump(Phone()))


class PhoneScreenExecutionTests(unittest.TestCase):
    def test_screen_size_uses_active_override_resolution(self):
        from phone_screen_agent import _screen_size

        class Phone:
            def _run(self, *args, **kwargs):
                return 0, "Physical size: 1080x2400\\nOverride size: 720x1600"

        self.assertEqual(_screen_size(Phone()), (720, 1600))

    def test_screen_size_does_not_guess_when_adb_fails(self):
        from phone_screen_agent import _screen_size

        class Phone:
            def _run(self, *args, **kwargs):
                return 1, "device offline"

        with self.assertRaisesRegex(RuntimeError, "ADB command failed"):
            _screen_size(Phone())

    def test_screen_size_rejects_missing_or_invalid_dimensions(self):
        from phone_screen_agent import _screen_size

        class Phone:
            def __init__(self, output):
                self.output = output

            def _run(self, *args, **kwargs):
                return 0, self.output

        for output in ("", "Physical size: 0x0", "Physical size: unknown"):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                _screen_size(Phone(output))

    class FailedPhone:
        def _run(self, *args, **kwargs):
            return 1, "device offline"

    def test_failed_tap_is_not_reported_as_success_or_saved_as_focus(self):
        phone = self.FailedPhone()
        state = {}
        element = {"id": 1, "x": 100, "y": 200, "label": "Message", "password": False}

        with self.assertRaisesRegex(RuntimeError, "device offline"):
            execute_phone_action(phone, {"action": "tap", "id": 1}, [element], state)

        self.assertNotIn("field", state)

    def test_failed_type_is_not_reported_as_success(self):
        with self.assertRaisesRegex(RuntimeError, "ADB command failed"):
            execute_phone_action(
                self.FailedPhone(), {"action": "type", "text": "hello"},
                [], {"field": {"password": False}},
            )

    def test_invalid_swipe_direction_is_rejected(self):
        from unittest.mock import patch

        phone = self.FailedPhone()
        with patch("phone_screen_agent._screen_size", return_value=(1080, 2400)):
            with self.assertRaisesRegex(ValueError, "unknown swipe direction"):
                execute_phone_action(phone, {"action": "swipe", "dir": "diagonal"}, [], {})

    def test_invalid_key_is_rejected_cleanly(self):
        with self.assertRaisesRegex(ValueError, "unsupported key"):
            execute_phone_action(self.FailedPhone(), {"action": "key", "key": "launch"}, [], {})


class ScreenActionSafetyTests(unittest.TestCase):
    def test_screen_enter_after_typing_requires_confirmation(self):
        reason = screen_risk_reason({"action": "press", "key": "enter"}, [], ['typed "hello"'])
        self.assertIn("confirming", reason)

    def test_phone_enter_in_editable_field_requires_confirmation(self):
        state = {"field": {"editable": True, "label": "Message"}}
        reason = phone_risk_reason({"action": "key", "key": "enter"}, [], state)
        self.assertIn("submitting", reason)

    def test_phone_tap_after_typing_requires_confirmation(self):
        history = ['typed "hello"']
        reason = phone_risk_reason({"action": "tap", "id": 3}, [], {}, history)
        self.assertIn("confirming", reason)

    def test_enter_without_recent_text_is_not_flagged(self):
        self.assertIsNone(screen_risk_reason({"action": "press", "key": "enter"}, [], []))
        self.assertIsNone(phone_risk_reason({"action": "key", "key": "enter"}, [], {}, []))

    def test_phone_enter_with_no_focused_field_is_safe(self):
        self.assertIsNone(phone_risk_reason({"action": "key", "key": "enter"}, [], {"field": None}, []))


class SelfHealingPatchTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, "sample.py")
        self.original = "value = 1\n"
        self.patched = "value = 2\n"
        with open(self.path, "w", encoding="utf-8") as stream:
            stream.write(self.original)
        self.agent = SelfHealingAgent()
        self.agent.pending_patch = (self.path, self.original, self.patched)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_apply_is_atomic_and_keeps_backup(self):
        ok, _ = self.agent.apply_pending_patch()

        self.assertTrue(ok)
        with open(self.path, "r", encoding="utf-8") as stream:
            self.assertEqual(stream.read(), self.patched)
        with open(self.path + ".bak", "r", encoding="utf-8") as stream:
            self.assertEqual(stream.read(), self.original)
        self.assertIsNone(self.agent.pending_patch)

    def test_refuses_to_overwrite_newer_source(self):
        with open(self.path, "w", encoding="utf-8") as stream:
            stream.write("value = 3\n")

        ok, message = self.agent.apply_pending_patch()

        self.assertFalse(ok)
        self.assertIn("changed after the patch was staged", message)
        with open(self.path, "r", encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "value = 3\n")


if __name__ == "__main__":
    unittest.main()
