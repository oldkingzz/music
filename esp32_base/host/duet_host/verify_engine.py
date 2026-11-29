"""The audio engine seen from the /verify server (VERIFY_CONTRACT.md section 5), behind a guarded import.

Agent A owns verify_audio.py (BoardPlayer) and verify_render.py (render_recorded); this file never defines them. Until
they exist (or when importing them fails) the stub here answers engine "not_available" with the reason, and the
server still works fully with output "mac".

    eng = load()                          # Engine: .ready, .note, .player_class, .render
    eng.render(notes, tonic, bpm, out_dir) -> dict (a song entry in the bundle's shape)   raises when not ready
"""
from __future__ import annotations

import importlib


class Engine:
    def __init__(self, player_class=None, render=None, note=""):
        self.player_class = player_class
        self.render_fn = render
        self.note = note

    @property
    def ready(self):
        return self.player_class is not None and self.render_fn is not None

    @property
    def state(self):
        return "ready" if self.ready else "not_available"

    def render(self, notes, tonic=None, bpm=None, out_dir=None):
        if self.render_fn is None:
            raise RuntimeError("the audio engine is not available: " + self.note)
        return self.render_fn(notes, tonic=tonic, bpm=bpm, out_dir=out_dir)


def load():
    """Import A's modules now (each call re-checks, so a module that lands later is picked up)."""
    notes, player, render = [], None, None
    try:
        va = importlib.import_module(f"{__package__}.verify_audio")
        player = getattr(va, "BoardPlayer", None)
        render = getattr(va, "render_recorded", None)
        if player is None:
            notes.append("verify_audio has no BoardPlayer")
    except Exception as e:                         # noqa: BLE001 - missing or broken: say why
        notes.append(f"verify_audio: {type(e).__name__}: {e}")
    if render is None:
        try:
            vr = importlib.import_module(f"{__package__}.verify_render")
            render = getattr(vr, "render_recorded", None)
            if render is None:
                notes.append("verify_render has no render_recorded")
        except Exception as e:                     # noqa: BLE001
            notes.append(f"verify_render: {type(e).__name__}: {e}")
    eng = Engine(player, render, "; ".join(notes)[:300] if not (player and render) else "verify_audio loaded")
    return eng
