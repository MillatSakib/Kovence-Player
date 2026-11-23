"""Pure, deterministic SyncPlanner for fitting dub clips into video timelines."""

from __future__ import annotations

from dataclasses import dataclass

from .timeline import ClipPlan, DubSegment, Slow


@dataclass
class PlannerState:
    audio_free: float = 0.0
    prev_start: float = 0.0


@dataclass
class PlannerConfig:
    max_audio_speed: float = 1.30
    overflow_strategy: str = "pause_video"  # pause_video | slow_video | none
    sync_tolerance: float = 2.0
    min_video_speed: float = 0.70


def plan_segments(
    segments: list[DubSegment],
    st: PlannerState,
    cfg: PlannerConfig,
    user_speed: float = 1.0,
) -> None:
    """
    Incrementally plan ClipPlan for each DubSegment in `segments`.

    All times are in video-timeline seconds divided by `user_speed`
    (wall-clock seconds at the current playback speed).
    """
    spd = max(0.1, float(user_speed))
    max_audio_speed = max(1.0, float(cfg.max_audio_speed))
    min_video_speed = max(0.1, min(0.99, float(cfg.min_video_speed)))

    for i, seg in enumerate(segments):
        s = seg.src_start / spd
        e = max(s + 0.05, seg.src_end / spd)
        nxt = segments[i + 1].src_start / spd if i + 1 < len(segments) else None
        available = max(e - s, (nxt - s - 0.05)) if nxt is not None else (e - s) + 1.0
        available = max(0.05, available)

        need = float(seg.clip_duration or 0.0)
        if need <= 0.0:
            seg.plan = ClipPlan(start=s, tempo=1.0, hold=0.0, slow=None)
            continue

        tempo = 1.0 if need <= available else min(need / available, max_audio_speed)
        eff = need / tempo  # wall seconds the clip occupies

        lateness = max(0.0, st.audio_free - s)
        hold = 0.0
        slow: Slow | None = None

        if lateness > cfg.sync_tolerance and cfg.overflow_strategy != "none":
            if cfg.overflow_strategy == "pause_video":
                hold = lateness
            else:  # slow_video
                win = max(0.0, s - st.prev_start)
                r = win / (win + lateness) if win > 0.0 else 0.0
                if win > 0.0 and r >= min_video_speed:
                    slow = Slow(from_t=st.prev_start, to_t=s, factor=r)
                else:
                    if win > 0.0:
                        slow = Slow(from_t=st.prev_start, to_t=s, factor=min_video_speed)
                    stretched = win * (1.0 / min_video_speed - 1.0)
                    hold = max(0.0, lateness - stretched)
            lateness = 0.0  # corrected

        start = s + lateness
        seg.plan = ClipPlan(start=start, tempo=tempo, hold=hold, slow=slow)
        st.audio_free = start + eff
        st.prev_start = start
