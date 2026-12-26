"""Pure, deterministic SyncPlanner for fitting dub clips into video timelines."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from .timeline import ClipPlan, DubSegment, Slow

_SEEK_SENT_BOUNDARY_RE = re.compile(r"(?<=[।৷?!؟])(?:\s+|$)|(?<=\.)(?=\s+)")
_SEEK_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[,;—–:،])\s+")


def _boundary_offsets(text: str, clip_duration: float, pattern: re.Pattern[str]) -> list[float]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean or clip_duration <= 0.0:
        return []
    parts = [p.strip() for p in pattern.split(clean) if p.strip()]
    if len(parts) < 2:
        return []
    weights = [max(4, len(p)) for p in parts]
    total = float(sum(weights))
    cum = 0.0
    out: list[float] = []
    for w in weights[:-1]:
        cum += w
        out.append((cum / total) * clip_duration)
    return out


def compute_mid_clip_seek_offset(
    src_start: float,
    src_end: float,
    clip_duration: float,
    target_pos: float,
    dst_text: str = "",
    *,
    min_skip_head_s: float = 0.65,
    min_tail_s: float = 0.45,
    max_snap_s: float = 0.85,
) -> float | None:
    """Map a seek position inside `[src_start, src_end]` to an unscaled audio clip offset.

    Returns:
    - `0.0` when landing near the start (play full sentence cleanly from 0.0s).
    - `offset_s` (optionally snapped within `±max_snap_s` to a sentence/clause boundary)
      so seeking back 5s into a 15s sentence plays only the matching remaining ~5s slice
      at natural speed instead of rushing the whole clip.
    - `None` when the remaining tail is too short (`< min_tail_s`), so the caller skips it.
    """
    if not (
        math.isfinite(src_start)
        and math.isfinite(src_end)
        and math.isfinite(clip_duration)
        and math.isfinite(target_pos)
    ):
        return 0.0
    seg_dur = src_end - src_start
    if seg_dur <= 0.2 or clip_duration <= 0.2 or target_pos <= src_start + min_skip_head_s:
        return 0.0
    if target_pos >= src_end:
        return None

    frac = max(0.0, min(1.0, (target_pos - src_start) / seg_dur))
    raw_offset = frac * clip_duration
    if clip_duration - raw_offset < min_tail_s:
        return None
    if raw_offset <= min_skip_head_s:
        return 0.0

    # Prefer snapping cleanly to a nearby sentence boundary, then clause boundary, within ±max_snap_s.
    max_allowed = max(0.0, clip_duration - min_tail_s)
    best: float | None = None
    best_dist = max_snap_s + 1e-6
    for pat in (_SEEK_SENT_BOUNDARY_RE, _SEEK_CLAUSE_BOUNDARY_RE):
        candidates = _boundary_offsets(dst_text, clip_duration, pat)
        if raw_offset <= max_snap_s:
            candidates = [0.0, *candidates]
        for cand in candidates:
            if cand > max_allowed:
                continue
            dist = abs(cand - raw_offset)
            if dist <= max_snap_s and dist < best_dist:
                best = cand
                best_dist = dist
        if best is not None:
            break

    chosen = raw_offset if best is None else best
    if chosen < 0.0:
        return 0.0
    if clip_duration - chosen < min_tail_s:
        return None
    return round(chosen, 3)


def compute_smooth_tempo_step(
    cur_tempo: float,
    rem_audio_s: float,
    avail_wall_s: float,
    *,
    dt_s: float,
    min_audio_speed: float,
    max_audio_speed: float,
    max_video_speed: float,
    user_speed: float = 1.0,
    gap_s: float = 0.05,
    span_to_next_s: float | None = None,
) -> tuple[float, float]:
    """Compute `(next_tempo, desired_tempo)` with adaptive slew-rate limiting.

    - Audio behind video (`rem_audio > avail_wall * cur_tempo`): ramps UP gradually
      (0.28x/s normally, scaling smoothly up to 0.65x/s when urgently behind).
    - Audio ahead of video: ramps DOWN gently (0.22x/s) toward 1.0x (or `min_audio_speed`
      when video fast-forward cannot absorb the lead).
    - Caps single-tick change at 0.06x and keeps a 0.025x deadband to avoid wobble.
    """
    min_a = max(0.50, min(1.00, float(min_audio_speed)))
    max_a = max(1.00, float(max_audio_speed))
    max_v = max(1.00, float(max_video_speed))
    cur = max(min_a, min(max_a, float(cur_tempo)))
    dt = max(0.02, min(0.25, float(dt_s)))
    if not (math.isfinite(rem_audio_s) and math.isfinite(avail_wall_s)):
        return cur, cur

    urgent = False
    if avail_wall_s <= 0.15:
        desired = max_a
        urgent = True
    else:
        needed = rem_audio_s / avail_wall_s
        if needed >= max_a * 1.12 or avail_wall_s <= 0.45:
            urgent = True
        if needed > 1.0:
            desired = min(max_a, needed)
            if desired < (max_a - 1e-4) and abs(desired - cur) <= 0.025:
                desired = cur
        elif max_v > 1.001:
            # Let video fast-forward keep voice natural near 1.0x when possible;
            # slow audio gently only if video fast-forward alone cannot absorb the lead
            # or when recovering down from an elevated tempo.
            raw_span = span_to_next_s if span_to_next_s is not None else (avail_wall_s + gap_s)
            min_video_budget = max(0.15, (raw_span / max_v) - gap_s)
            if cur > 1.02 and rem_audio_s <= avail_wall_s * 0.96:
                desired = max(1.0, min(max_a, needed))
            elif rem_audio_s < min_video_budget * 0.95 and min_a < 0.999:
                desired = max(min_a, min(1.0, rem_audio_s / min_video_budget))
            elif cur < 0.99 and rem_audio_s >= min_video_budget * 1.02:
                desired = min(1.0, max(min_a, rem_audio_s / min_video_budget))
            else:
                desired = cur
        else:
            desired = max(min_a, min(1.0, needed))
            if desired > (min_a + 1e-4) and desired < (1.0 - 1e-4) and abs(desired - cur) <= 0.025:
                desired = cur

    desired = max(min_a, min(max_a, desired))
    err = desired - cur
    abs_err = abs(err)
    if abs_err <= 0.005:
        return desired, desired

    if err > 0.0:
        if urgent:
            max_rate = 0.65
        else:
            # Smoothly scale between 0.28x/s (calm drift) and 0.55x/s (tight deadline).
            urgency = max(0.0, min(1.0, (2.2 - avail_wall_s) / 1.8))
            max_rate = 0.28 + 0.27 * urgency
    else:
        # Relax slightly more gently so voice deceleration sounds completely natural.
        max_rate = 0.22

    step = math.copysign(min(abs_err, max_rate * dt, 0.06), err)
    nxt = max(min_a, min(max_a, cur + step))
    return nxt, desired


@dataclass
class PlannerState:
    audio_free: float = 0.0
    prev_start: float = 0.0
    pending_slow: Slow | None = None
    win_floor: float = 0.0


@dataclass
class PlannerConfig:
    max_audio_speed: float = 1.40
    min_audio_speed: float = 1.0
    inter_sentence_gap: float = 0.05
    max_bridge_gap: float = 0.0
    overflow_strategy: str = "pause_video"  # pause_video | slow_video | none
    sync_tolerance: float = 2.0
    min_video_speed: float = 0.80
    max_video_speed: float = 1.0


def compute_target_slot_seconds(
    src_start: float,
    src_end: float,
    next_src_start: float | None = None,
    *,
    user_speed: float = 1.0,
    inter_sentence_gap: float = 0.22,
    max_bridge_gap: float = 6.0,
    fallback_pad: float = 0.0,
) -> float:
    """Compute ideal dubbed speech duration for a full-stop sentence.

    Targets `next_src_start - inter_sentence_gap` so sentences flow naturally with
    only a subtle full-stop breath gap (~0.22 s), while guarding against unnatural
    stretching across long multi-second silent screen pauses (> `max_bridge_gap`).
    """
    spd = max(0.1, float(user_speed))
    s = float(src_start) / spd
    e = max(s + 0.05, float(src_end) / spd)
    speech_dur = max(0.2, e - s)
    gap = max(0.02, float(inter_sentence_gap))
    if next_src_start is None:
        return max(0.2, speech_dur + float(fallback_pad))

    nxt = max(e, float(next_src_start) / spd)
    orig_gap = max(0.0, nxt - e)
    if nxt - s > gap + 0.2:
        slot_until_next = nxt - s - gap
    else:
        slot_until_next = max(speech_dur, nxt - s - 0.05)

    if max_bridge_gap > 0.0 and orig_gap > max_bridge_gap:
        # Genuine long screen pause: match sentence speaking span plus a modest tail.
        return max(0.2, min(slot_until_next, speech_dur + min(orig_gap * 0.25, 1.5)))
    return max(0.2, slot_until_next)


def _plan_adaptive_segment(
    start: float,
    e: float,
    nxt: float,
    need: float,
    *,
    gap: float,
    max_bridge: float,
    min_audio_speed: float,
    max_audio_speed: float,
    max_video_speed: float,
    overflow_strategy: str = "pause_video",
    min_video_speed: float = 0.80,
    sync_tolerance: float = 2.0,
) -> tuple[float, Slow | None, float]:
    """Compute (tempo, next_fwd_slow, next_audio_free) between `start` and `nxt`.

    Prefers keeping the dubbed voice natural around 1.00× and fast-forwarding
    the video across the gap up to `max_video_speed`, only gently nudging voice
    tempo down to `min_audio_speed` when video fast-forward hits its cap, or
    proactively slowing video down to `min_video_speed` when overflowing beyond
    `sync_tolerance` in `slow_video` mode.
    """
    rem_media = max(0.2, nxt - start)
    orig_gap = max(0.0, nxt - e)
    speech_span = max(0.2, e - min(start, e))

    if max_bridge > 0.0 and orig_gap > max_bridge:
        # Genuine long screen pause: pace speech for talking window and fast-forward silent wait.
        speech_slot = max(0.2, min(rem_media - gap, speech_span + min(orig_gap * 0.25, 1.5)))
        if max_video_speed > 1.001:
            tempo = 1.0 if need <= speech_slot else min(max_audio_speed, need / speech_slot)
        else:
            tempo = max(min_audio_speed, min(max_audio_speed, need / speech_slot))
        eff = need / tempo
        tail_from = min(nxt, max(e, start + eff + gap))
        if max_video_speed > 1.001 and (nxt - tail_from) >= 0.4:
            v_factor = round(max_video_speed, 4)
            fwd_slow = Slow(from_t=tail_from, to_t=nxt, factor=v_factor)
            video_wall = max(0.0, tail_from - start) + (nxt - tail_from) / v_factor
            return tempo, fwd_slow, max(0.0, nxt + (eff + gap - video_wall))
        return tempo, None, start + eff + gap

    rem_slot_1x = max(0.2, rem_media - gap)
    if need > rem_slot_1x:
        tempo = min(max_audio_speed, need / rem_slot_1x)
        eff = need / tempo
        voice_end = start + eff + gap
        if (
            overflow_strategy == "slow_video"
            and min_video_speed < 0.999
            and (voice_end - nxt) > sync_tolerance
            and rem_media >= 0.4
        ):
            v_factor = max(min_video_speed, rem_media / max(0.2, voice_end - start))
            v_factor = round(min(0.98, v_factor), 4)
            fwd_slow = Slow(from_t=start, to_t=nxt, factor=v_factor)
            video_wall = rem_media / v_factor
            return tempo, fwd_slow, max(0.0, nxt + ((eff + gap) - video_wall))
        return tempo, None, voice_end

    voice_wall_1x = need + gap
    ideal_v = rem_media / max(0.2, voice_wall_1x)
    v_factor = 1.0
    if max_video_speed <= 1.001:
        tempo = max(min_audio_speed, min(1.0, need / rem_slot_1x))
    elif ideal_v <= 1.03 and min_audio_speed < 0.999 and (need / rem_slot_1x) >= max(0.95, min_audio_speed):
        tempo = need / rem_slot_1x
    elif ideal_v <= max_video_speed:
        v_factor = ideal_v
        tempo = 1.0
    else:
        v_factor = max_video_speed
        video_wall = rem_media / v_factor
        budget = max(0.2, video_wall - gap)
        tempo = max(min_audio_speed, min(1.0, need / budget))

    eff = need / tempo
    if v_factor > 1.001:
        fwd_slow = Slow(from_t=start, to_t=nxt, factor=v_factor)
        video_wall = rem_media / v_factor
        return tempo, fwd_slow, max(0.0, nxt + (eff + gap - video_wall))
    return tempo, None, start + eff + gap


def plan_active_transition(
    cur_wall: float,
    active_seg: DubSegment,
    next_seg: DubSegment,
    st: PlannerState,
    cfg: PlannerConfig,
    user_speed: float = 1.0,
    active_remaining_wall: float | None = None,
) -> None:
    """Populate `st` across an already-playing `_active_seg` and `all_ready[0]` during replanning."""
    if active_seg.plan is None:
        return
    spd = max(0.1, float(user_speed))
    gap = max(0.02, float(cfg.inter_sentence_gap))
    min_video_speed = max(0.1, min(1.0, float(cfg.min_video_speed)))
    max_video_speed = max(1.0, float(cfg.max_video_speed))
    max_bridge = max(0.0, float(cfg.max_bridge_gap))

    if active_remaining_wall is not None:
        active_end = cur_wall + max(0.0, float(active_remaining_wall))
    else:
        active_end = max(
            cur_wall,
            active_seg.plan.start + float(active_seg.clip_duration or 0.0) / max(0.5, active_seg.plan.tempo),
        )
    nxt = max(cur_wall, next_seg.src_start / spd)
    existing_sl = next_seg.plan.slow if next_seg.plan is not None else None

    fwd_slow: Slow | None = None
    if (
        existing_sl is not None
        and (existing_sl.from_t - 0.05) <= cur_wall <= existing_sl.to_t
        and (
            existing_sl.factor <= 1.0
            or (cur_wall + max(0.0, existing_sl.to_t - cur_wall) / max(0.25, existing_sl.factor))
            >= (active_end + gap - 0.15)
        )
    ):
        fwd_slow = existing_sl
    elif (
        cfg.overflow_strategy == "slow_video"
        and min_video_speed < 0.999
        and (nxt - cur_wall) >= 0.25
        and ((active_end + gap) - nxt) > cfg.sync_tolerance
    ):
        voice_rem = max(0.2, (active_end - cur_wall) + gap)
        s_factor = max(min_video_speed, min(0.98, (nxt - cur_wall) / voice_rem))
        fwd_slow = Slow(from_t=cur_wall, to_t=nxt, factor=round(s_factor, 4))
    elif (
        max_video_speed > 1.001
        and cfg.overflow_strategy != "none"
        and (nxt - cur_wall) > ((active_end - cur_wall) + gap + 0.20)
    ):
        orig_gap = max(0.0, next_seg.src_start - active_seg.src_end) / spd
        if max_bridge > 0.0 and orig_gap > max_bridge:
            tail_from = min(nxt, max(cur_wall, active_seg.src_end / spd, active_end + gap))
            if (nxt - tail_from) >= 0.4:
                fwd_slow = Slow(from_t=tail_from, to_t=nxt, factor=round(max_video_speed, 4))
        else:
            voice_rem = max(0.2, (active_end - cur_wall) + gap)
            v_factor = min(max_video_speed, (nxt - cur_wall) / voice_rem)
            if v_factor > 1.03:
                fwd_slow = Slow(from_t=cur_wall, to_t=nxt, factor=round(v_factor, 4))

    st.prev_start = active_seg.plan.start
    st.win_floor = cur_wall
    st.pending_slow = fwd_slow
    if fwd_slow is not None:
        from_clamped = max(cur_wall, fwd_slow.from_t)
        video_wall = max(0.0, from_clamped - cur_wall) + max(0.0, fwd_slow.to_t - from_clamped) / max(0.25, fwd_slow.factor)
        st.audio_free = max(cur_wall, fwd_slow.to_t + ((active_end + gap - cur_wall) - video_wall))
    else:
        st.audio_free = max(cur_wall, active_end + gap)


def plan_segments(
    segments: list[DubSegment],
    st: PlannerState,
    cfg: PlannerConfig,
    user_speed: float = 1.0,
    now_wall: float | None = None,
    clip_offsets: dict[int, float] | None = None,
) -> None:
    """
    Incrementally plan ClipPlan for each DubSegment in `segments`.

    All times are in video-timeline seconds divided by `user_speed`
    (wall-clock seconds at the current playback speed).
    """
    spd = max(0.1, float(user_speed))
    max_audio_speed = max(1.0, float(cfg.max_audio_speed))
    min_audio_speed = max(0.5, min(1.0, float(cfg.min_audio_speed)))
    min_video_speed = max(0.1, min(1.0, float(cfg.min_video_speed)))
    max_video_speed = max(1.0, float(cfg.max_video_speed))
    gap = max(0.02, float(cfg.inter_sentence_gap))
    max_bridge = max(0.0, float(cfg.max_bridge_gap))
    adaptive = min_audio_speed < 0.999 or max_video_speed > 1.001 or max_bridge > 0.0

    for i, seg in enumerate(segments):
        s = seg.src_start / spd
        e = max(s + 0.05, seg.src_end / spd)
        nxt_raw = segments[i + 1].src_start if i + 1 < len(segments) else None
        nxt = max(s + 0.05, nxt_raw / spd) if nxt_raw is not None else None

        slow: Slow | None = st.pending_slow
        st.pending_slow = None

        raw_need = float(seg.clip_duration or 0.0)
        if not math.isfinite(raw_need) or raw_need <= 0.0:
            seg.plan = ClipPlan(start=s, tempo=1.0, hold=0.0, slow=slow)
            continue
        offset_trim = float(clip_offsets.get(seg.id, 0.0)) if clip_offsets else 0.0
        if not math.isfinite(offset_trim) or offset_trim < 0.0:
            offset_trim = 0.0
        need = max(0.15, raw_need - offset_trim)

        lateness = max(0.0, st.audio_free - s)
        hold = 0.0

        # When audio engine is already idle past `s`, no hold is needed — play immediately at `now_wall`
        # and compress tempo to catch up instead of pretending `s` is in the future.
        idle_late = now_wall is not None and s < now_wall and st.audio_free <= (now_wall + 0.05)

        if not idle_late and lateness > cfg.sync_tolerance and cfg.overflow_strategy != "none":
            if cfg.overflow_strategy == "pause_video":
                hold = lateness
            else:  # slow_video
                win_start = max(st.prev_start, st.win_floor)
                win = max(0.0, s - win_start)
                # Credit only incremental slowdown beyond any stretch already applied by `slow`
                already_factor = slow.factor if (slow is not None and slow.factor > 0.0) else 1.0
                already_stretch = win * max(0.0, (1.0 / already_factor) - 1.0)
                max_stretch = win * max(0.0, (1.0 / min_video_speed) - 1.0)
                extra_stretch = max(0.0, max_stretch - already_stretch)
                if win > 0.0 and lateness <= extra_stretch:
                    eff_factor = min(already_factor, win / (win + already_stretch + lateness))
                    slow = Slow(from_t=win_start, to_t=s, factor=max(min_video_speed, eff_factor))
                else:
                    if win > 0.0 and already_factor > min_video_speed:
                        slow = Slow(from_t=win_start, to_t=s, factor=min_video_speed)
                    hold = max(0.0, lateness - extra_stretch)
            lateness = 0.0  # corrected

        start = s + lateness
        eff_start = max(start, now_wall) if now_wall is not None else start
        next_fwd_slow: Slow | None = None

        if not adaptive:
            available = max(0.2, (nxt - eff_start - 0.05) if nxt is not None else (e - s + 1.0))
            tempo = 1.0 if need <= available else min(need / available, max_audio_speed)
            eff = need / tempo
            audio_free_after = eff_start + eff
        elif nxt is not None and cfg.overflow_strategy != "none":
            eff_nxt = max(eff_start + 0.05, nxt)
            tempo, next_fwd_slow, audio_free_after = _plan_adaptive_segment(
                eff_start,
                e,
                eff_nxt,
                need,
                gap=gap,
                max_bridge=max_bridge,
                min_audio_speed=min_audio_speed,
                max_audio_speed=max_audio_speed,
                max_video_speed=max_video_speed,
                overflow_strategy=cfg.overflow_strategy,
                min_video_speed=min_video_speed,
                sync_tolerance=cfg.sync_tolerance,
            )
        elif nxt is not None:
            # overflow_strategy == "none" under adaptive bounds: speed up only, no holds/video speedups
            rem_slot = max(0.2, nxt - eff_start - gap)
            tempo = 1.0 if need <= rem_slot else min(max_audio_speed, need / rem_slot)
            eff = need / tempo
            audio_free_after = eff_start + eff + gap
        else:
            slot_last = max(0.2, e - eff_start)
            tempo = 1.0 if need <= slot_last else min(max_audio_speed, need / slot_last)
            eff = need / tempo
            audio_free_after = eff_start + eff + gap

        seg.plan = ClipPlan(start=start, tempo=tempo, hold=hold, slow=slow)
        st.audio_free = audio_free_after
        st.pending_slow = next_fwd_slow
        st.prev_start = start
        st.win_floor = start
