"""/verify against the REAL simulator (board_sim --live, target "sim-live") through the real panel server on an
ephemeral port. Plain unittest.

    cd host && $PY tests/test_verify_sim.py

Touches no hardware: the target is always "sim-live", never "auto" or a /dev path; no Mac microphone or speaker; no
network (weather is a stand-in); temporary state folder; the songs folder is a temporary synthetic bundle. The
simulator's button (SIM_BUTTON) is pressed in real time. Parts that need the 0.7.0 simulator (capabilities btn / oled /
rgb, section 3 of VERIFY_CONTRACT.md) print a loud SKIP line on an older simulator instead of passing silently.
"""
import sys
import time
import unittest
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from duet_host import proto  # noqa: E402
from duet_host.link import SIM_EXE  # noqa: E402
from test_verify_api import Base, wait_until  # noqa: E402


def press(app, lk, level):
    # SIM_BUTTON is fire-and-forget (Link.send has its own write lock and only this thread uses that frame's seq):
    # taking app.link_lock here would stretch the click timing by the session thread's ticks
    lk.sim_button(level)


def click(app, lk, n, hold=0.12, gap=0.15):
    for i in range(n):
        press(app, lk, True)
        time.sleep(hold)
        press(app, lk, False)
        if i < n - 1:
            time.sleep(gap)


class TestVerifySim(Base):
    @classmethod
    def setUpClass(cls):
        if not SIM_EXE.exists():
            raise unittest.SkipTest(f"SKIP: the simulator is not built ({SIM_EXE})")
        super().setUpClass()
        import duet_host.link as linkmod
        from duet_host import webapp
        webapp.Link = linkmod.Link                 # the real driver: Link.open("sim-live") starts board_sim --live

    def connect_sim(self):
        st, r = self.h.json("POST", "/api/verify/connect", {"target": "sim-live"})
        self.assertEqual(st, 200, r)
        self.assertTrue(r["ok"], r)
        self.lk = self.app.link
        self.assertEqual(self.lk.port, "sim-live")
        return r

    def board_state(self):
        with self.app.link_lock:
            return self.lk.board_state()

    def stage1(self, r):
        cap = set(r["board"]["cap"])
        missing = self.state()["board"].get("missing") or []
        if not {"btn", "oled", "rgb"} <= cap or {"host_beat", "events", "oled_text", "rgb", "board_state"} & set(missing):
            print(f"\n*** SKIP (stage 1 not complete in this simulator / driver): cap={sorted(cap)} "
                  f"ver={r['board']['ver']} missing driver calls={missing} - gestures / OLED / RGB parts not run ***",
                  flush=True)
            return False
        return True

    def test_session_and_page_take(self):
        r = self.connect_sim()
        b = r["board"]
        self.assertTrue(b["simulator"])
        self.assertEqual(b["kind"], "simulator")
        self.assertTrue(any("connected to the simulator (sim-live)" in e["what_en"] for e in self.state()["log"]))
        self.assertTrue(wait_until(lambda: self.state()["session"]["ticks"] > 5, 3.0))
        # the page's single: the simulator records its built-in melody (labelled), a second single stops it
        st, res = self.post("/api/verify/gesture", {"gesture": "single", "simulated": True})
        self.assertEqual(st, 200, res)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "recording", 3.0), self.state()["m1"])
        self.assertTrue(self.state()["m1"]["fake_mic"])
        time.sleep(2.2)
        self.post("/api/verify/gesture", {"gesture": "single", "simulated": True})
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] in ("playing", "idle"), 3.0))
        s = self.state()
        self.assertGreaterEqual(len(s["m1"]["notes"]), 2, s["m1"])
        self.post("/api/verify/gesture", {"gesture": "single", "simulated": True})     # stop the playback
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "idle", 3.0))
        causes = [e["cause"] for e in self.state()["log"] if "board" in e["what_en"] and "the board" in e["what_en"]]
        self.assertIn("page", causes)
        st, cur = self.h.json("GET", "/api/take/current")                 # /dev sees the same take
        self.assertEqual(len(cur["notes"]), len(self.state()["m1"]["notes"]))

    def test_gestures_on_the_simulator_button(self):
        r = self.connect_sim()
        if not self.stage1(r):
            return
        self.assertTrue(wait_until(lambda: (self.state()["board"].get("readback") or {}).get("host_present"), 4.0))
        rev = self.state()["rev"]
        click(self.app, self.lk, 2)
        self.assertTrue(wait_until(lambda: self.state()["module"] == 2, 3.0), self.state()["log"][:3])
        s = self.state()
        self.assertEqual(s["board"]["last_gesture"]["gesture"], "double")
        self.assertGreater(s["rev"], rev)
        self.assertTrue(any(e["cause"] == "board" and "double" in e["what_en"] for e in s["log"]))
        # the board shows what the server says (read back, no eyes)
        self.assertTrue(wait_until(lambda: self.board_state()["screen_lines"][:1] == ["M2 backing"], 4.0))
        bs = self.board_state()
        self.assertEqual(bs["screen_source"], "host")
        self.assertEqual(bs["screen_lines"][:4], self.state()["oled"])
        click(self.app, self.lk, 3)
        self.assertTrue(wait_until(lambda: self.state()["module"] == 3, 3.0))
        press(self.app, self.lk, True)
        time.sleep(1.0)
        press(self.app, self.lk, False)
        self.assertTrue(wait_until(lambda: self.state()["module"] == "cat", 3.0))
        self.assertTrue(wait_until(lambda: self.board_state()["screen_breathe"], 4.0))
        click(self.app, self.lk, 4)
        ok = wait_until(lambda: "no action" in self.state()["log"][0]["what_en"], 3.0)
        self.assertTrue(ok, ([e["what_en"] for e in self.state()["log"][:2]], self.board_state()))
        # a single on the board: the board records by itself, the server does not toggle again
        click(self.app, self.lk, 1)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] == "recording", 3.0))
        time.sleep(1.0)
        self.assertEqual(self.state()["m1"]["state"], "recording", "a second toggle stopped the take")
        click(self.app, self.lk, 1)
        self.assertTrue(wait_until(lambda: self.state()["m1"]["state"] != "recording", 3.0))
        with self.app.link_lock:
            self.lk.take_ctrl(proto.TK_CMD_STOP_PLAYBACK)

    def test_simulator_dies(self):
        self.connect_sim()
        self.assertTrue(wait_until(lambda: self.state()["session"]["ticks"] > 3, 3.0))
        self.lk.t.p.kill()                         # the "board" goes away
        self.assertTrue(wait_until(lambda: not self.state()["board"]["connected"], 4.0))
        s = self.state()
        self.assertIn("link down", s["board"]["reason"])
        self.assertFalse(s["session"]["session"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
