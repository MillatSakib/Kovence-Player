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


def _clamp_f(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(x: float) -> float:
    t = _clamp_f(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
    lag_s: float = 0.0,
    max_drift_s: float = 5.0,
) -> tuple[float, float]:
    """Compute `(next_tempo, desired_tempo)` with dual-regime smooth slew-rate limiting.

    - Inside `max_drift_s`: gentle glide (0.08x/s up, 0.07x/s down) with deadband so speed
      changes remain nearly imperceptible.
    - Beyond `max_drift_s`: accelerates smoothly (0.25x/s..0.60x/s up) to recalibrate
      back inside the smooth drift window.
    """
    min_a = max(0.50, min(1.00, float(min_audio_speed)))
    max_a = max(1.00, float(max_audio_speed))
    max_v = max(1.00, float(max_video_speed))
    drift_limit = max(1.0, float(max_drift_s))
    cur = _clamp_f(float(cur_tempo), min_a, max_a)
    dt = _clamp_f(float(dt_s), 0.0, 0.25)
    if not (math.isfinite(rem_audio_s) and math.isfinite(avail_wall_s)):
        return cur, cur

    eff_lag = max(0.0, float(lag_s)) if math.isfinite(lag_s) else 0.0
    if avail_wall_s <= 0.15:
        desired = max_a
        eff_lag = max(eff_lag, drift_limit + 1.0)
    else:
        needed = rem_audio_s / avail_wall_s
        if needed > 1.0:
            desired = min(max_a, needed)
            if desired < (max_a - 1e-4) and abs(desired - cur) <= 0.04:
                desired = cur
        elif max_v > 1.001:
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
            if desired > (min_a + 1e-4) and desired < (1.0 - 1e-4) and abs(desired - cur) <= 0.04:
                desired = cur

    desired = _clamp_f(desired, min_a, max_a)
    err = desired - cur
    abs_err = abs(err)
    if abs_err <= 0.005:
        return desired, desired

    if err > 0.0:
        if eff_lag > drift_limit:
            w = _clamp_f((eff_lag / drift_limit - 1.0) / 0.50, 0.0, 1.0)
            max_rate = 0.25 + 0.35 * w
        else:
            max_rate = 0.08
    else:
        max_rate = 0.14 if cur > 1.02 and eff_lag <= 0.25 * drift_limit else 0.07

    step = math.copysign(min(abs_err, max_rate * dt, 0.06), err)
    nxt = _clamp_f(cur + step, min_a, max_a)
    return nxt, desired


class SmoothSpeedController:
    """Dual-regime broadcast smooth adaptive speed controller.

    Combines multi-chunk causal lookahead, bounded drift absorption, inter-chunk
    pace continuity, asymmetric tail freeze, and dual-regime slew-rate ramping:
    - Within `max_drift_s` (default 5.0s): glides gently (<= 0.08x/s up, <= 0.07x/s
      down, <= +-0.04x between back-to-back sentences) while a bounded leaky
      integrator prevents sustained steady-state lag from stalling.
    - Beyond `max_drift_s`: switches continuously into fast recalibration
      (0.25x/s..0.60x/s up toward `max_audio_speed`) until drift returns inside
      the smooth window, then settles gently back down.
    """

    DEFAULT_CHARS_PER_SEC = 13.5
    MIN_CHARS_PER_SEC = 8.0
    MAX_CHARS_PER_SEC = 22.0

    HORIZON_MAX_CHUNKS = 8
    HORIZON_MAX_SPAN_S = 32.0
    SILENCE_BREAK_S = 3.0

    MAX_BOUNDARY_STEP_UP = 0.04
    MAX_BOUNDARY_STEP_DOWN = 0.04
    MAX_LEAD_BOUNDARY_STEP_DOWN = 0.06
    MAX_RECAL_BOUNDARY_STEP_UP = 0.10
    SILENCE_GAP_MIN_S = 1.2
    SILENCE_DECAY_PER_S = 0.16

    LEAD_TRIGGER_S = 0.5
    EARLY_FINISH_TRIGGER_S = 0.8

    MID_CHUNK_TAIL_FREEZE_S = 1.0
    MID_CHUNK_TAIL_PROGRESS = 0.72
    MID_CHUNK_MAX_DEVIATION = 0.15
    MID_CHUNK_DEADBAND = 0.04
    MID_CHUNK_EMA_ALPHA = 0.22
    MID_CHUNK_RECAL_ALPHA = 0.65
    BOUNDARY_TARGET_EMA_ALPHA = 0.45

    RAMP_UP_CALM_PER_S = 0.08
    RAMP_DOWN_CALM_PER_S = 0.07
    RAMP_DOWN_LEAD_PER_S = 0.14
    RAMP_UP_RECAL_MIN_PER_S = 0.25
    RAMP_UP_RECAL_MAX_PER_S = 0.60

    LAG_IN_DEADBAND_RATIO = 0.12
    LAG_IN_MAX_FRAC = 0.50
    LAG_OUT_KNEE_RATIO = 0.35
    INTEGRATOR_GAIN = 0.035
    INTEGRATOR_DECAY = 0.15
    INTEGRATOR_MAX = 0.35

    def __init__(self) -> None:
        self._chars_per_sec_ema: float = self.DEFAULT_CHARS_PER_SEC
        self._has_active_pace: bool = False
        self._current_rate: float = 1.0
        self._target_rate: float = 1.0
        self._chunk_start_rate: float = 1.0
        self._last_chunk_end_pos: float = -1.0
        self._last_user_speed: float = 1.0
        self._lag_integrator: float = 0.0
        self._lead_accel_down: bool = False

    def reset(
        self,
        *,
        base_rate: float = 1.0,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
    ) -> None:
        min_a = max(0.50, min(1.00, float(min_audio_speed)))
        max_a = max(1.00, float(max_audio_speed))
        base = round(_clamp_f(float(base_rate), min_a, max_a), 4)
        self._has_active_pace = False
        self._current_rate = base
        self._target_rate = base
        self._chunk_start_rate = base
        self._last_chunk_end_pos = -1.0
        self._lag_integrator = 0.0
        self._lead_accel_down = False

    @property
    def current_rate(self) -> float:
        return self._current_rate

    @property
    def target_rate(self) -> float:
        return self._target_rate

    @property
    def integrator(self) -> float:
        return self._lag_integrator

    def seed_pace(
        self,
        rate: float,
        *,
        user_speed: float = 1.0,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
    ) -> float:
        """Seed active pace cleanly without touching private controller fields."""
        eff_floor, eff_max, _base_pace = self._effective_bounds(
            user_speed, min_audio_speed, max_audio_speed
        )
        clamped = round(_clamp_f(float(rate) if math.isfinite(float(rate)) else _base_pace, eff_floor, eff_max), 4)
        self._current_rate = clamped
        self._target_rate = clamped
        self._chunk_start_rate = clamped
        self._has_active_pace = True
        self._last_user_speed = max(0.1, float(user_speed))
        return clamped

    @staticmethod
    def _effective_bounds(
        user_speed: float,
        min_audio_speed: float,
        max_audio_speed: float,
    ) -> tuple[float, float, float]:
        """Return `(eff_floor, eff_max, base_pace)` coupled to absolute video `user_speed`."""
        spd = max(0.25, float(user_speed) if math.isfinite(float(user_speed)) else 1.0)
        min_a = max(0.50, min(1.00, float(min_audio_speed)))
        max_a = max(1.00, float(max_audio_speed))
        # Scale catch-up headroom proportionally with user_speed (e.g. 1.40x at 1x -> 3.50x at 2.5x,
        # 5.60x at 4.0x, capped at DubAudioPlayer's 8.0x ceiling) so higher speeds preserve 1x rules.
        eff_max = min(8.00, max(max_a, spd * max_a)) if spd > 1.0 else max_a
        eff_floor = max(0.50, spd) if spd < min_a else min_a
        base_pace = _clamp_f(spd, eff_floor, eff_max)
        return eff_floor, eff_max, base_pace

    def observe_chunk_duration(self, text: str, audio_dur_s: float) -> None:
        ln = len((text or "").strip())
        if ln < 6 or not math.isfinite(audio_dur_s) or audio_dur_s < 0.4:
            return
        sample = _clamp_f(ln / audio_dur_s, self.MIN_CHARS_PER_SEC, self.MAX_CHARS_PER_SEC)
        self._chars_per_sec_ema = self._chars_per_sec_ema * 0.85 + sample * 0.15

    def _estimate_duration_s(self, seg: DubSegment) -> float:
        dur = float(seg.clip_duration or 0.0)
        if math.isfinite(dur) and dur > 0.05:
            return dur
        ln = max(4, len((seg.dst_text or seg.src_text or "").strip()))
        return _clamp_f(ln / self._chars_per_sec_ema, 0.45, 25.0)

    def _dual_regime_lag_rate(
        self,
        lag_s: float,
        max_drift_s: float,
        base_floor: float,
        max_a: float,
    ) -> float:
        """Continuous dual-regime target rate curve from `lag_s` relative to `max_drift_s`."""
        if max_a <= base_floor + 1e-4:
            return max_a
        drift_limit = max(1.0, float(max_drift_s))
        u = max(0.0, lag_s) / drift_limit
        span = max_a - base_floor
        if u <= 1.0:
            x = (u - self.LAG_IN_DEADBAND_RATIO) / (1.0 - self.LAG_IN_DEADBAND_RATIO)
            s_in = _smoothstep(x)
            frac = min(1.0, self.LAG_IN_MAX_FRAC * s_in + self._lag_integrator)
            return base_floor + span * frac
        # Outside smooth drift window: continuous at u=1.0, steep quadratic recalibration toward max_a.
        w = _clamp_f((u - 1.0) / self.LAG_OUT_KNEE_RATIO, 0.0, 1.0)
        s_out = 1.0 - (1.0 - w) * (1.0 - w)
        at_one = base_floor + span * min(1.0, self.LAG_IN_MAX_FRAC + self._lag_integrator)
        return at_one + (max_a - at_one) * s_out

    def compute_horizon_rate(
        self,
        seg: DubSegment,
        upcoming_segs: list[DubSegment],
        video_pos_s: float,
        rem_audio_s: float | None = None,
        *,
        user_speed: float = 1.0,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        max_video_speed: float = 1.50,
        max_drift_s: float = 5.0,
        gap_s: float = 0.22,
    ) -> tuple[float, float, float, float]:
        """Return `(horizon_rate, lag_s, lead_s, projected_early_s)` in wall-clock units."""
        spd = max(0.1, float(user_speed))
        eff_floor, max_a, base_pace = self._effective_bounds(
            spd, min_audio_speed, max_audio_speed
        )
        max_v = max(1.00, float(max_video_speed))
        drift_limit = max(1.0, float(max_drift_s))
        gap = max(0.02, float(gap_s))
        base_floor = base_pace if max_v > 1.001 else eff_floor

        full_audio = max(0.05, self._estimate_duration_s(seg))
        active_audio = max(0.05, float(rem_audio_s) if rem_audio_s is not None else full_audio)
        audio_progress = _clamp_f(1.0 - active_audio / full_audio, 0.0, 1.0) if rem_audio_s is not None else 0.0
        audio_timeline_pos = seg.src_start + audio_progress * max(0.0, seg.src_end - seg.src_start)
        signed_err_wall = (video_pos_s - audio_timeline_pos) / spd
        lag_s = max(0.0, signed_err_wall)
        lead_s = max(0.0, -signed_err_wall)

        now_wall = video_pos_s / spd
        audio_tl_wall = audio_timeline_pos / spd
        next_seg = upcoming_segs[0] if upcoming_segs else None
        slot_end_media = max(seg.src_end, next_seg.src_start) if next_seg is not None else seg.src_end
        proj_finish_wall = now_wall + active_audio / max(eff_floor, self._current_rate)
        projected_early_s = max(0.0, (slot_end_media / spd) - proj_finish_wall)

        # Build contiguous lookahead horizon (<= 8 chunks, <= 32s span, stop at >3s silence).
        horizon: list[DubSegment] = [seg]
        prev_end = seg.src_end / spd
        for c in upcoming_segs:
            if len(horizon) >= self.HORIZON_MAX_CHUNKS:
                break
            c_start_w = c.src_start / spd
            if (c_start_w - now_wall) > self.HORIZON_MAX_SPAN_S:
                break
            if (c_start_w - prev_end) > self.SILENCE_BREAK_S:
                break
            horizon.append(c)
            prev_end = max(prev_end, c.src_end / spd)

        after_horizon = upcoming_segs[len(horizon) - 1] if len(horizon) - 1 < len(upcoming_segs) else None
        headroom = max(0.0, drift_limit - lag_s)
        max_drift_cap = max(0.95, drift_limit * 0.45)
        drift_allowance = min(max_drift_cap, headroom * 0.55)
        tau = (
            _clamp_f(drift_limit * 1.0, 2.5, 5.5)
            if lag_s > drift_limit * 0.7
            else _clamp_f(drift_limit * 1.5, 4.5, 9.0)
        )

        def _is_feasible(rate: float) -> bool:
            cursor = now_wall
            for k, ch in enumerate(horizon):
                audio_k = active_audio if k == 0 else self._estimate_duration_s(ch)
                release = cursor if k == 0 else max(cursor, ch.src_start / spd)
                finish = release + audio_k / rate
                if k == 0 and len(horizon) > 1 and finish <= (horizon[1].src_start / spd) - 0.05:
                    return True
                nxt_ch = horizon[k + 1] if (k + 1) < len(horizon) else after_horizon
                ch_end_w = ch.src_end / spd
                if nxt_ch is not None:
                    nxt_start_w = nxt_ch.src_start / spd
                    tail_slack = _clamp_f(nxt_start_w - ch_end_w, 0.2, 1.6)
                    deadline_k = max(ch_end_w, min(nxt_start_w, ch_end_w + tail_slack))
                else:
                    deadline_k = ch_end_w + 0.6
                is_last = k == (len(horizon) - 1)
                allow_k = (
                    (drift_allowance if len(horizon) == 1 else min(0.25, drift_allowance * 0.35))
                    if is_last
                    else drift_allowance
                )
                delta_k = max(0.5, deadline_k - audio_tl_wall)
                residual_allow = lag_s * math.exp(-delta_k / tau) if lag_s > 0.0 else 0.0
                if finish > deadline_k + max(allow_k, residual_allow) + 0.02:
                    return False
                cursor = finish
            return True

        # Lower bound stays at base_pace when video fast-forward covers calm gaps; otherwise can gently dip to eff_floor.
        lo_bound = base_floor
        if max_v <= 1.001 and eff_floor < base_pace - 0.001 and lag_s < 0.25:
            lo_bound = eff_floor
        elif max_v > 1.001 and eff_floor < base_pace - 0.001 and next_seg is not None and lag_s < 0.25:
            raw_span = max(0.2, (next_seg.src_start / spd) - now_wall)
            min_video_budget = max(0.15, (raw_span / max_v) - gap)
            if active_audio < min_video_budget * 0.92:
                lo_bound = max(eff_floor, min(base_pace, active_audio / min_video_budget))

        bottleneck = lo_bound
        if not _is_feasible(lo_bound):
            if not _is_feasible(max_a):
                bottleneck = max_a
            else:
                lo, hi = lo_bound, max_a
                for _ in range(12):
                    mid = (lo + hi) * 0.5
                    if _is_feasible(mid):
                        hi = mid
                    else:
                        lo = mid
                bottleneck = hi

        lag_rate = self._dual_regime_lag_rate(lag_s, drift_limit, base_pace, max_a)
        rate = max(bottleneck, lag_rate) if lag_s > self.LAG_IN_DEADBAND_RATIO * drift_limit else bottleneck

        scale = max(1.0, spd)
        # Protect ultra-short words (< 0.9s) from abrupt speedup unless past 70% of drift budget
        if (
            rem_audio_s is None
            and active_audio < 0.9
            and lag_s < drift_limit * 0.7
            and len(horizon) == 1
        ):
            rate = min(rate, base_pace + 0.12 * scale)

        rate = _clamp_f(rate, eff_floor, max_a)
        if abs(rate - base_pace) < 0.025 * scale and lag_s < drift_limit * 0.5:
            rate = base_pace
        return round(rate, 4), lag_s, lead_s, projected_early_s

    def decide_chunk_start(
        self,
        seg: DubSegment,
        upcoming_segs: list[DubSegment],
        video_pos_s: float,
        *,
        rem_audio_s: float | None = None,
        user_speed: float = 1.0,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        max_video_speed: float = 1.50,
        max_drift_s: float = 5.0,
        gap_s: float = 0.22,
    ) -> float:
        """Choose a smooth starting tempo preserving continuity across consecutive sentences."""
        spd = max(0.1, float(user_speed))
        eff_floor, max_a, base_pace = self._effective_bounds(
            spd, min_audio_speed, max_audio_speed
        )
        drift_limit = max(1.0, float(max_drift_s))
        self.observe_chunk_duration(seg.dst_text or seg.src_text or "", float(seg.clip_duration or 0.0))

        horizon_rate, lag_s, lead_s, projected_early_s = self.compute_horizon_rate(
            seg,
            upcoming_segs,
            video_pos_s,
            rem_audio_s,
            user_speed=spd,
            min_audio_speed=min_audio_speed,
            max_audio_speed=max_audio_speed,
            max_video_speed=max_video_speed,
            max_drift_s=drift_limit,
            gap_s=gap_s,
        )
        speed_changed = abs(spd - self._last_user_speed) >= 0.05
        self._last_user_speed = spd

        is_ahead_or_early = horizon_rate < self._current_rate and (
            lead_s >= self.LEAD_TRIGGER_S or projected_early_s >= self.EARLY_FINISH_TRIGGER_S
        )
        self._lead_accel_down = is_ahead_or_early

        scale = max(1.0, spd)
        chosen = horizon_rate
        next_target = horizon_rate
        if self._has_active_pace and not speed_changed:
            gap_wall = (
                max(0.0, (video_pos_s - self._last_chunk_end_pos) / spd)
                if self._last_chunk_end_pos >= 0.0
                else 0.0
            )
            is_real_pause = gap_wall >= self.SILENCE_GAP_MIN_S
            extra_step = (
                (gap_wall - self.SILENCE_GAP_MIN_S) * self.SILENCE_DECAY_PER_S * scale
                if is_real_pause
                else 0.0
            )
            recalibrating = lag_s > drift_limit

            # Decay accumulated drift integrator cleanly across real pauses or when ahead.
            if gap_wall >= 4.0 or lead_s >= self.LEAD_TRIGGER_S:
                self._lag_integrator = 0.0
            elif is_real_pause:
                self._lag_integrator = max(0.0, self._lag_integrator - (gap_wall - 0.5) * 0.12)

            max_up = (self.MAX_RECAL_BOUNDARY_STEP_UP if recalibrating else self.MAX_BOUNDARY_STEP_UP) * scale + extra_step
            max_down = (
                self.MAX_LEAD_BOUNDARY_STEP_DOWN if is_ahead_or_early else self.MAX_BOUNDARY_STEP_DOWN
            ) * scale + extra_step

            if is_real_pause or is_ahead_or_early or recalibrating:
                next_target = horizon_rate
            else:
                next_target = _clamp_f(
                    self._target_rate * (1.0 - self.BOUNDARY_TARGET_EMA_ALPHA)
                    + horizon_rate * self.BOUNDARY_TARGET_EMA_ALPHA,
                    eff_floor,
                    max_a,
                )
            delta = next_target - self._current_rate
            if delta > max_up:
                chosen = self._current_rate + max_up
            elif delta < -max_down:
                chosen = self._current_rate - max_down
            else:
                chosen = next_target
        elif not self._has_active_pace and lag_s <= drift_limit:
            # First clip after start/seek starts gently near base_pace rather than jumping aggressively.
            chosen = _clamp_f(horizon_rate, eff_floor, min(max_a, base_pace + 0.12 * scale))

        chosen = round(_clamp_f(chosen, eff_floor, max_a), 4)
        if abs(chosen - base_pace) < 0.025 * scale and lag_s < drift_limit * 0.5:
            chosen = round(base_pace, 4)

        self._has_active_pace = True
        self._current_rate = chosen
        self._target_rate = round(_clamp_f(next_target, eff_floor, max_a), 4)
        self._chunk_start_rate = chosen
        return chosen

    def update_mid_chunk_target(
        self,
        seg: DubSegment,
        upcoming_segs: list[DubSegment],
        video_pos_s: float,
        rem_audio_s: float,
        *,
        dt_s: float,
        user_speed: float = 1.0,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        max_video_speed: float = 1.50,
        max_drift_s: float = 5.0,
        gap_s: float = 0.22,
    ) -> tuple[float, float]:
        """Update target tempo & anti-drift integrator; returns `(target_rate, lag_s)`."""
        eff_floor, max_a, _base_pace = self._effective_bounds(
            user_speed, min_audio_speed, max_audio_speed
        )
        drift_limit = max(1.0, float(max_drift_s))
        dt = _clamp_f(float(dt_s), 0.0, 0.25)

        self._target_rate = _clamp_f(self._target_rate, eff_floor, max_a)
        horizon_rate, lag_s, lead_s, projected_early_s = self.compute_horizon_rate(
            seg,
            upcoming_segs,
            video_pos_s,
            rem_audio_s,
            user_speed=user_speed,
            min_audio_speed=min_audio_speed,
            max_audio_speed=max_audio_speed,
            max_video_speed=max_video_speed,
            max_drift_s=drift_limit,
            gap_s=gap_s,
        )

        # Continuous leaky integrator (zero deadzone): prevents sustained steady-state lag inside smooth window.
        u_now = lag_s / drift_limit
        if lead_s > 0.30 or u_now <= 0.18:
            self._lag_integrator = max(0.0, self._lag_integrator - self.INTEGRATOR_DECAY * dt)
        else:
            self._lag_integrator = min(self.INTEGRATOR_MAX, self._lag_integrator + min(1.2, u_now) * self.INTEGRATOR_GAIN * dt)

        is_ahead_or_early = horizon_rate < self._current_rate and (
            lead_s >= self.LEAD_TRIGGER_S or projected_early_s >= self.EARLY_FINISH_TRIGGER_S
        )
        self._lead_accel_down = is_ahead_or_early
        recalibrating = lag_s > drift_limit

        full_audio = max(0.05, self._estimate_duration_s(seg))
        progress = _clamp_f(1.0 - rem_audio_s / full_audio, 0.0, 1.0)
        in_tail = rem_audio_s < self.MID_CHUNK_TAIL_FREEZE_S or progress > self.MID_CHUNK_TAIL_PROGRESS
        # Freeze upward speedups in tail ONLY while inside the smooth drift window.
        if in_tail and not recalibrating and (not is_ahead_or_early or horizon_rate >= self._target_rate):
            return round(self._target_rate, 4), lag_s

        scale = max(1.0, float(user_speed))
        if abs(horizon_rate - self._target_rate) < self.MID_CHUNK_DEADBAND * scale and not recalibrating:
            return round(self._target_rate, 4), lag_s

        if recalibrating:
            blended = self._target_rate * (1.0 - self.MID_CHUNK_RECAL_ALPHA) + horizon_rate * self.MID_CHUNK_RECAL_ALPHA
        elif is_ahead_or_early:
            blended = horizon_rate
        else:
            blended = self._target_rate * (1.0 - self.MID_CHUNK_EMA_ALPHA) + horizon_rate * self.MID_CHUNK_EMA_ALPHA
            blended = _clamp_f(
                blended,
                self._chunk_start_rate - self.MID_CHUNK_MAX_DEVIATION * scale,
                self._chunk_start_rate + self.MID_CHUNK_MAX_DEVIATION * scale,
            )

        self._target_rate = round(_clamp_f(blended, eff_floor, max_a), 4)
        return self._target_rate, lag_s

    def step_ramp(
        self,
        dt_s: float,
        *,
        user_speed: float = 1.0,
        min_audio_speed: float = 0.95,
        max_audio_speed: float = 1.40,
        lag_s: float = 0.0,
        max_drift_s: float = 5.0,
    ) -> float:
        """Advance `current_rate` toward `target_rate` with dual-regime slew-rate limiting."""
        eff_floor, max_a, _base_pace = self._effective_bounds(
            user_speed, min_audio_speed, max_audio_speed
        )
        drift_limit = max(1.0, float(max_drift_s))
        tgt = _clamp_f(self._target_rate, eff_floor, max_a)
        cur = _clamp_f(self._current_rate, eff_floor, max_a)
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            self._current_rate = round(cur, 4)
            return self._current_rate

        scale = max(1.0, float(user_speed))
        safe_dt = min(float(dt_s), 0.25)
        diff = tgt - cur
        if abs(diff) <= 0.002 * scale:
            self._current_rate = round(tgt, 4)
            return self._current_rate

        if diff > 0.0:
            if lag_s > drift_limit:
                w = _clamp_f((lag_s / drift_limit - 1.0) / 0.50, 0.0, 1.0)
                ramp_up = self.RAMP_UP_RECAL_MIN_PER_S + (
                    self.RAMP_UP_RECAL_MAX_PER_S - self.RAMP_UP_RECAL_MIN_PER_S
                ) * w
            else:
                ramp_up = self.RAMP_UP_CALM_PER_S
            step = min(diff, ramp_up * scale * safe_dt, 0.06 * scale)
            nxt = cur + step
        else:
            ramp_down = self.RAMP_DOWN_LEAD_PER_S if self._lead_accel_down else self.RAMP_DOWN_CALM_PER_S
            step = max(diff, -ramp_down * scale * safe_dt, -0.06 * scale)
            nxt = cur + step

        self._current_rate = round(_clamp_f(nxt, eff_floor, max_a), 4)
        return self._current_rate

    def note_chunk_finished(self, video_pos_s: float) -> None:
        if math.isfinite(video_pos_s) and video_pos_s >= 0.0:
            self._last_chunk_end_pos = float(video_pos_s)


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
    max_drift: float = 5.0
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
    base_max_audio_speed = max(1.0, float(cfg.max_audio_speed))
    max_audio_speed = (
        min(8.0, max(base_max_audio_speed, spd * base_max_audio_speed))
        if spd > 1.0
        else base_max_audio_speed
    )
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
