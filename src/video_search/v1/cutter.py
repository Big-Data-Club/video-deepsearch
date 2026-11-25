"""Video Deepsearch v1.0 Stage-1 `2x2` motion-strip helpers and Stage-2 paragraph/visual cutters.

Implements:
  - Stage-1 chronological `2x2` / `1x2` high-resolution motion strips (`896x504` / `896x280`)
    for multi-frame clips with real visual change (`change >= 0.10`), blended 50/50 with crisp
    single-frame scores on lecture/slide videos.
  - Stage-2 route-aware boundary cutting with v1.0 Fixes #1, #2, and #3:
    * Fix #1 (Capped Peak Threshold): `min(0.45, peak - 1.25)` on speech/slides and
      `min(0.55, peak - 1.40)` on visual keyframes so `+3.5` peak moments keep `+0.60` neighbors.
    * Fix #2 (Topic-Aware Left Rewind): `36s` rewind on standard queries and `85s` (`+-90s` window)
      on `<= 3`-word broad topic queries, respecting speaker pauses (`gap < 1.8s–2.5s`).
    * Fix #3 (Clean Right Cutoff & Animation Visual Routing): tighter right stop (`min(0.25, peak - 1.55)`)
      and keyframe scene cutting whenever `p_screen >= 0.85` with `>= 3` nearby frames (or `>= 0.80` with `>= 6`).
"""
from __future__ import annotations

from PIL import Image, ImageDraw


def active_frames_for_clip(video: dict, cs: float, ce: float, fallback_idx: int) -> list[dict]:
    frames = video["frames"]
    pre = [f for f in frames if float(f["t"]) <= cs + 0.5]
    inside = [f for f in frames if cs + 0.5 < float(f["t"]) <= ce + 0.5]
    act: list[dict] = []
    if pre:
        act.append(pre[-1])
    act.extend(inside)
    if not act:
        act = [frames[fallback_idx]]
    seen: set[str] = set()
    uniq: list[dict] = []
    for f in act:
        if f["path"] not in seen:
            seen.add(f["path"])
            uniq.append(f)
    return uniq


def has_real_visual_motion(uniq_frames: list[dict], change_thr: float = 0.10) -> bool:
    if len(uniq_frames) < 2:
        return False
    max_chg = max((float(f.get("change", 0.15)) for f in uniq_frames[1:]), default=0.0)
    return max_chg >= change_thr


def make_hires_motion_strip(uniq_frames: list[dict]) -> Image.Image:
    """Build a chronological `1x2` (`896x280`) or `2x2` (`896x504`) strip keeping slide formulas crisp."""
    if len(uniq_frames) == 2:
        tw, th = 448, 280
        canvas = Image.new("RGB", (tw * 2, th), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for k, fr in enumerate(uniq_frames):
            gx = k * tw
            with Image.open(fr["path"]) as im:
                rgb = im.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(rgb, (gx, 0))
            draw.rectangle((gx + 4, 4, gx + 24, 22), fill=(0, 0, 0))
            draw.text((gx + 9, 6), str(k + 1), fill=(255, 230, 80))
        return canvas

    idxs = [int(round(i * (len(uniq_frames) - 1) / 3.0)) for i in range(4)]
    chosen = [uniq_frames[i] for i in idxs]
    tw, th = 448, 252
    canvas = Image.new("RGB", (tw * 2, th * 2), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for k, fr in enumerate(chosen):
        gx, gy = (k % 2) * tw, (k // 2) * th
        with Image.open(fr["path"]) as im:
            rgb = im.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(rgb, (gx, gy))
        draw.rectangle((gx + 4, gy + 4, gx + 24, gy + 22), fill=(0, 0, 0))
        draw.text((gx + 9, gy + 6), str(k + 1), fill=(255, 230, 80))
    return canvas


def cut_span_v1(
    steps: list[dict],
    anchor_t: float,
    query_text: str,
) -> tuple[float, float]:
    """v1.0 paragraph/slide boundary cutter (Fixes #1 + #2 + #3)."""
    if not steps:
        return max(0.0, anchor_t - 8.0), anchor_t + 16.0

    vals = [float(st["score"]) for st in steps]
    core_idxs = [i for i, st in enumerate(steps) if st.get("is_core")]
    if not core_idxs:
        best_i = min(range(len(steps)), key=lambda i: abs(0.5 * (steps[i]["start"] + steps[i]["end"]) - anchor_t))
        core_idxs = [best_i]

    peak = max(vals[i] for i in core_idxs)
    lo_i, hi_i = min(core_idxs), max(core_idxs)

    while lo_i < hi_i and vals[lo_i] < 0.0 and float(steps[lo_i]["end"]) <= anchor_t + 1.0:
        lo_i += 1

    is_broad_topic = len(query_text.strip().split()) <= 3
    if is_broad_topic:
        l_thr = max(0.05, min(0.28, peak - 1.45))
        r_thr = max(-0.30, min(0.20, peak - 1.65))
        max_pre = 85.0
    else:
        l_thr = max(0.18, min(0.45, peak - 1.25))
        r_thr = max(-0.22, min(0.25, peak - 1.55))
        max_pre = 36.0

    while lo_i > 0 and (anchor_t - float(steps[lo_i - 1]["start"])) <= max_pre:
        gap_prev = max(0.0, float(steps[lo_i]["start"]) - float(steps[lo_i - 1]["end"]))
        if vals[lo_i - 1] >= l_thr and gap_prev < 2.5:
            lo_i -= 1
        elif (
            lo_i >= 2
            and gap_prev < 1.5
            and vals[lo_i - 1] >= l_thr - 0.35
            and vals[lo_i - 2] >= l_thr + 0.12
            and (anchor_t - float(steps[lo_i - 2]["start"])) <= max_pre
            and max(0.0, float(steps[lo_i - 1]["start"]) - float(steps[lo_i - 2]["end"])) < 1.8
        ):
            lo_i -= 2
        else:
            break

    while hi_i + 1 < len(steps):
        if vals[hi_i + 1] >= r_thr:
            hi_i += 1
        elif hi_i + 2 < len(steps) and vals[hi_i + 1] >= r_thr - 1.0 and vals[hi_i + 2] >= r_thr + 0.2:
            hi_i += 2
        else:
            break

    s, e = float(steps[lo_i]["start"]), float(steps[hi_i]["end"])
    if vals[lo_i] < 0.5 and s < anchor_t < e and (anchor_t - s) > 6.0 and lo_i == min(core_idxs):
        s = max(s, anchor_t - 4.0)
    return s, max(s + 1.0, e)


def cut_visual_span_v1(
    vsteps: list[dict],
    clip_start: float,
    clip_end: float,
    anchor_t: float,
) -> tuple[float, float]:
    """v1.0 visual keyframe cutter with capped peak threshold (`min(0.55, peak - 1.40)`)."""
    if not vsteps:
        return clip_start, max(clip_start + 1.5, clip_end)

    vals = [float(st["score"]) for st in vsteps]
    core_idxs = [i for i, st in enumerate(vsteps) if st.get("is_core")]
    if not core_idxs:
        best_i = min(range(len(vsteps)), key=lambda i: abs(0.5 * (vsteps[i]["start"] + vsteps[i]["end"]) - anchor_t))
        core_idxs = [best_i]

    peak_i = max(core_idxs, key=lambda i: vals[i])
    peak = vals[peak_i]
    if peak < 0.15:
        return clip_start, max(clip_start + 1.5, clip_end)

    lo_i = hi_i = peak_i
    thr = max(0.20, min(0.55, peak - 1.40))

    while lo_i > 0:
        if vals[lo_i - 1] >= thr:
            lo_i -= 1
        elif lo_i >= 2 and vals[lo_i - 1] >= thr - 0.85 and vals[lo_i - 2] >= thr + 0.15:
            lo_i -= 2
        else:
            break

    while hi_i + 1 < len(vsteps):
        if vals[hi_i + 1] >= thr:
            hi_i += 1
        elif hi_i + 2 < len(vsteps) and vals[hi_i + 1] >= thr - 0.85 and vals[hi_i + 2] >= thr + 0.15:
            hi_i += 2
        else:
            break

    s, e = float(vsteps[lo_i]["start"]), float(vsteps[hi_i]["end"])
    return s, max(s + 1.5, e)
