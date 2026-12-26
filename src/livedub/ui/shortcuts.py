"""Keyboard shortcut metadata and conflict detection."""

from __future__ import annotations

SHORTCUT_LABELS: dict[str, str] = {
    "play_pause": "Play / Pause",
    "play_pause_alt": "Play / Pause (Alt)",
    "open_file": "Open File(s)",
    "open_url": "Open URL",
    "seek_back_short": "Seek Back (Short)",
    "seek_fwd_short": "Seek Forward (Short)",
    "seek_back_tiny": "Seek Back (1 s)",
    "seek_fwd_tiny": "Seek Forward (1 s)",
    "seek_back_long": "Seek Back (Long)",
    "seek_fwd_long": "Seek Forward (Long)",
    "volume_up": "Volume Up",
    "volume_down": "Volume Down",
    "mute": "Mute",
    "fullscreen": "Fullscreen",
    "toggle_playlist": "Toggle Playlist",
    "always_on_top": "Always on Top",
    "next_track": "Next Track",
    "prev_track": "Previous Track",
    "speed_down": "Speed -0.25×",
    "speed_up": "Speed +0.25×",
    "speed_reset": "Reset Speed (1.0×)",
    "frame_back": "Frame Back",
    "frame_fwd": "Frame Forward",
    "screenshot": "Screenshot",
    "ab_loop": "A-B Loop",
    "media_info": "Media Info",
    "sub_track": "Next Subtitle Track",
    "sub_visible": "Toggle Subtitles",
    "audio_track": "Next Audio Track",
    "sub_delay_down": "Subtitle Delay -100 ms",
    "sub_delay_up": "Subtitle Delay +100 ms",
    "audio_delay_down": "Audio Delay -100 ms",
    "audio_delay_up": "Audio Delay +100 ms",
    "toggle_dub": "Toggle Live Dubbing",
    "replay_sentence": "Replay Current Sentence",
    "dub_offset_down": "Dub Offset -100 ms",
    "dub_offset_up": "Dub Offset +100 ms",
    "dub_settings": "Dubbing Settings",
    "settings": "Settings",
    "quit": "Quit",
}


def find_shortcut_conflicts(shortcuts: dict[str, str]) -> dict[str, list[str]]:
    """Return {key_seq: [action_keys]} for any key sequence assigned to >1 action (or reserved Escape)."""
    from PySide6.QtGui import QKeySequence

    by_seq: dict[str, list[str]] = {}
    for action, seq in shortcuts.items():
        raw = seq.strip()
        if not raw:
            continue
        norm = QKeySequence(raw).toString(QKeySequence.SequenceFormat.PortableText) or raw
        by_seq.setdefault(norm, []).append(action)
    conflicts = {seq: acts for seq, acts in by_seq.items() if len(acts) > 1}
    if "Esc" in by_seq or "Escape" in by_seq:
        esc_key = "Esc" if "Esc" in by_seq else "Escape"
        acts = list(by_seq.get("Esc", [])) + list(by_seq.get("Escape", []))
        conflicts[esc_key] = [*acts, "(Reserved: Exit Fullscreen)"]
    return conflicts
