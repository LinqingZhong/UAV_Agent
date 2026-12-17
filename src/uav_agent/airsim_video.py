"""Review video of one recorded AirSim mission round (airsim_run mission --record).

  python -m uav_agent.airsim_video ROUND_MEMORY_DIR [--out video.mp4] [--speed 4] [--title TEXT]
Layout: drone camera top-left, the agent's decisions (from its event log) bottom-left, and on the right the LiDAR map
the robot built in flight (top-down slice at flight height, north up) with its track, the planner's current path and
goal, the camera field of view, cloud sightings, rejected look-alikes and the photographed subject.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CJK = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
FONT_LAT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
W, H, LW = 1280, 720, 800
FOV_DEG = 85.0


class Text:
    """Mixed-script text: Latin runs in DejaVu, the rest in Droid Sans Fallback."""

    def __init__(self):
        self.cache = {}

    def fonts(self, size):
        if size not in self.cache:
            self.cache[size] = (ImageFont.truetype(FONT_LAT, size), ImageFont.truetype(FONT_CJK, size))
        return self.cache[size]

    def runs(self, s):
        out = []
        for ch in s:
            lat = ord(ch) < 0x2000 or 0x2190 <= ord(ch) < 0x2700  # arrows, maths, stars: DejaVu has them
            if out and out[-1][0] == lat:
                out[-1][1] += ch
            else:
                out.append([lat, ch])
        return out

    def width(self, s, size):
        fl, fc = self.fonts(size)
        return sum((fl if lat else fc).getlength(r) for lat, r in self.runs(s))

    def draw(self, d, xy, s, size, fill):
        fl, fc = self.fonts(size)
        x, y = xy
        for lat, r in self.runs(s):
            d.text((x, y), r, font=fl if lat else fc, fill=fill)
            x += (fl if lat else fc).getlength(r)

    def wrap(self, s, size, width):
        lines, cur = [], ''
        for ch in s:
            if self.width(cur + ch, size) > width:
                lines.append(cur)
                cur = '      ' + ch
            else:
                cur += ch
        return lines + [cur]


def _parts(parts: dict) -> str:
    names = {'shell': '外壳', 'handle': '提手', 'body': '主体', 'lid': '盖子'}
    out = []
    for part, info in (parts or {}).items():
        visible = info.get('visible') in (True, 'true')
        out.append(f'{names.get(part, part)}{info.get("value") if visible else "不可见"}')
    return '，'.join(out)


def _located(e: dict):
    """Depth-located (x, y) of a detection record, or None."""
    box, depth = e.get('box_1000'), e.get('subject_depth_m')
    if not box or depth is None or e.get('observer_pose_m') is None:
        return None
    angle = e['heading_rad'] - math.atan(((box[0] + box[2]) / 1000 - 1) * math.tan(math.radians(FOV_DEG / 2)))
    p = e['observer_pose_m']
    return p[0] + depth * math.cos(angle), p[1] + depth * math.sin(angle)


def caption(kind: str, e: dict) -> str | None:
    if kind == 'mission_started':
        return f'任务（云端改写后）：{e.get("instruction", "")}'
    if kind == 'instruction_planned':
        names = {
            'takeoff': '起飞',
            'map_area': '建图',
            'photograph_object': '找到并拍照',
            'find': '寻找',
            'land': '降落',
        }
        return '步骤：' + ' → '.join(names.get(s['skill'], s['skill']) for s in e.get('steps', []))
    if kind == 'takeoff_completed':
        return '起飞完成，开始用 LiDAR 点云建图'
    if kind == 'keyframe':
        return '关键帧 → 云端普查（框出所有相似工具箱，逐部件报颜色）'
    if kind == 'survey_detection':
        verdict = {True: '符合', False: '不符', None: '关键部件看不到'}[e.get('match')]
        return f'云端普查：工具箱（{_parts(e.get("parts"))}）→ {verdict}'
    if kind == 'candidate_rejected':
        return f'排除干扰物 @({e["xy"][0]:.1f}, {e["xy"][1]:.1f})，之后不再追它'
    if kind == 'rejected_candidate_skipped':
        return '检测落在已排除的干扰物位置 → 跳过'
    if kind == 'object_view':
        return f'近看家具 @({e["center"][0]:.1f}, {e["center"][1]:.1f})（远处看不清桌上小物）'
    if kind == 'area_mapped':
        return f'建图完成：关键帧 {e.get("keyframes")}，云端调用 {e.get("cloud_calls")}'
    if kind == 'target_recalled':
        return '回到看到目标的视点'
    if kind == 'direct_subject_approach':
        return f'深度测得目标 {e["depth_m"]:.1f} m → 规划器直飞 {e["leg_m"]:.1f} m 到拍照位'
    if kind == 'closeup_checked':
        verdict = {True: '通过', False: '不符', None: '未确认'}[e.get('match')]
        return f'近距复核：{_parts(e.get("parts"))} → {verdict}'
    if kind == 'final_closeup_checked':
        return f'拍照前最终复核：{_parts(e.get("parts"))} → {"通过" if e.get("match") else "未通过"}'
    if kind == 'photo_distance_checked':
        est = (e.get('estimate') or {}).get('estimate_m')
        if est is None:
            return None
        hi = e['target_interval_m'][1]
        return f'深度测距 {est:.2f} m（要求 ≤ {hi:.2f} m）→ {"合格，完整入画 → 拍照" if e.get("accepted") else "需靠近"}'
    if kind == 'photo_saved':
        return '拍照'
    if kind == 'mission_finished':
        return '任务结束'
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('round', type=Path, help='the round memory directory (contains events.sqlite3 and rec/)')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--speed', type=float, default=4.0)
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--title', default='real_uav_agent · 室内工具箱搜索')
    a = ap.parse_args(argv)
    rec_dir = a.round / 'rec'
    frames = [json.loads(line) for line in open(rec_dir / 'frames.jsonl')]
    meta = json.loads((rec_dir / 'map_meta.json').read_text())
    result = {}
    for path in glob.glob(str(a.round.parent / 'round_*.json')):
        data = json.loads(Path(path).read_text())
        if data.get('memory') == str(a.round):
            result = data
    db = sqlite3.connect(a.round / 'events.sqlite3')
    events = [
        (t, k, json.loads(p))
        for t, k, p in db.execute('select timestamp, kind, payload from events order by seq')
    ]
    t0 = next((t for t, k, _ in events if k == 'mission_started'), frames[0]['t'])

    # map crop: everything the robot saw plus its track, 1 m margin
    origin, cell = np.array(meta['origin']), meta['cell']
    last_map = next(f['map'] for f in reversed(frames) if f.get('map'))
    with np.load(rec_dir / 'maps' / last_map) as m:
        shape = tuple(m['shape'])
        seen = np.unpackbits(m['seen'])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    ii, jj = np.nonzero(seen)
    xs = np.concatenate([origin[0] + (ii + 0.5) * cell, [f['pose'][0] for f in frames]])
    ys = np.concatenate([origin[1] + (jj + 0.5) * cell, [f['pose'][1] for f in frames]])
    x_lo, x_hi, y_lo, y_hi = xs.min() - 1, xs.max() + 1, ys.min() - 1, ys.max() + 1
    map_h = H - 120
    scale = min(470 / (y_hi - y_lo), map_h / (x_hi - x_lo))
    mx0 = LW + (480 - (y_hi - y_lo) * scale) / 2
    my0 = 34

    def px(x, y):  # north (x) up, west (y) left
        return mx0 + (y_hi - y) * scale, my0 + (x_hi - x) * scale

    def map_image(name):
        with np.load(rec_dir / 'maps' / name) as m:
            n = shape[0] * shape[1]
            occ = np.unpackbits(m['occupied'])[:n].reshape(shape).astype(bool)
            sn = np.unpackbits(m['seen'])[:n].reshape(shape).astype(bool)
        img = np.full(shape + (3,), (52, 56, 64), np.uint8)
        img[sn] = (214, 218, 222)
        img[occ] = (30, 30, 34)
        i0, i1 = int((x_lo - origin[0]) / cell), int((x_hi - origin[0]) / cell)
        j0, j1 = int((y_lo - origin[1]) / cell), int((y_hi - origin[1]) / cell)
        crop = img[max(0, i0) : i1, max(0, j0) : j1][::-1, ::-1]  # rows: north up; cols: west left
        pil = Image.fromarray(np.ascontiguousarray(crop))
        return pil.resize(
            (max(1, round(pil.width * cell * scale)), max(1, round(pil.height * cell * scale))), Image.NEAREST
        )

    T = Text()
    out = a.out or a.round / 'review.mp4'
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (W, H))
    camera, base, track, log = None, None, [], []
    rejected, sightings, photo, confirmed = [], [], None, None
    replans = brakes = 0
    ei = 0
    end_hold = 0
    for n, fr in enumerate(frames):
        while ei < len(events) and events[ei][0] <= fr['t']:
            t, kind, e = events[ei]
            ei += 1
            text = caption(kind, e)
            if text:
                log.append((t - t0, text, kind))
            if kind == 'candidate_rejected':
                rejected.append(e['xy'][:2])
            if kind == 'semantic_sighting_indexed' and e.get('confirmed'):
                q = _located(e)
                if q:
                    sightings.append(q)
            if kind == 'observation' and e.get('confirmed') and e.get('box_1000'):
                confirmed = e
            # the evaluator ends a successful episode on the first scoring frame, often before the agent's own save
            if (kind == 'photo_distance_checked' and e.get('accepted')) or kind == 'photo_saved':
                photo = _located(confirmed) if confirmed else photo
                end_hold = 3
        replans += sum(1 for w in fr.get('flight_events', []) if w in ('replan', 'stuck_replan'))
        brakes += sum(1 for w in fr.get('flight_events', []) if w == 'brake')
        if fr.get('image'):
            camera = Image.open(rec_dir / 'frames' / fr['image']).convert('RGB').resize((LW, 450))
        if fr.get('map'):
            base = map_image(fr['map'])
        track.append(fr['pose'][:2])

        cv_ = Image.new('RGB', (W, H), (22, 24, 28))
        d = ImageDraw.Draw(cv_)
        if camera is not None:
            cv_.paste(camera, (0, 0))
        d.rectangle([0, 0, 250, 28], fill=(0, 0, 0))
        T.draw(d, (8, 4), f'无人机相机  云台俯仰 {fr["pitch_deg"]:.0f}°', 17, (255, 255, 255))
        if photo is not None:
            d.rectangle([4, 4, LW - 4, 446], outline=(40, 220, 90), width=5)
        # decisions
        y = 458
        t_rel = fr['t'] - t0
        speed = math.hypot(*fr['velocity'][:2])
        T.draw(
            d,
            (10, y),
            f'{a.title}    t = {max(0.0, t_rel):5.0f} s    速度 {speed:.2f} m/s    ×{a.speed:g} 回放',
            19,
            (255, 255, 255),
        )
        y += 28
        lines = []
        for t, text, kind in log[-8:]:
            colour = (
                (120, 230, 140)
                if kind in ('photo_saved', 'final_closeup_checked')
                else (255, 140, 120)
                if kind in ('candidate_rejected', 'rejected_candidate_skipped')
                else (205, 205, 205)
            )
            for k, line in enumerate(T.wrap(f'{t:5.0f}s  {text}', 15, LW - 24)[:2]):
                lines.append((line, colour))
        for line, colour in lines[-((H - y - 6) // 19) :]:
            T.draw(d, (10, y), line, 15, colour)
            y += 19
        # map
        T.draw(d, (LW + 10, 8), 'LiDAR 实时建图（飞行高度切片，北向上）', 16, (255, 255, 255))
        if base is not None:
            cv_.paste(base, (int(round(mx0)), my0))
        heading = fr['heading']
        u, w_ = px(*fr['pose'][:2])
        span = math.radians(FOV_DEG / 2)
        wedge = [(u, w_)] + [
            px(fr['pose'][0] + 2.5 * math.cos(heading + s), fr['pose'][1] + 2.5 * math.sin(heading + s))
            for s in np.linspace(-span, span, 9)
        ]
        overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(overlay).polygon(wedge, fill=(255, 210, 60, 70))
        cv_.paste(overlay, (0, 0), overlay)
        d = ImageDraw.Draw(cv_)
        if len(track) > 1:
            d.line([px(*q) for q in track], fill=(40, 110, 240), width=2)
        if fr.get('path'):
            d.line([(u, w_)] + [px(*q) for q in fr['path']], fill=(30, 190, 80), width=2)
        if fr.get('goal') and fr.get('nav_state') not in (None, 'arrived'):
            gu, gw = px(*fr['goal'][:2])
            d.rectangle([gu - 4, gw - 4, gu + 4, gw + 4], outline=(220, 40, 220), width=2)
        for q in sightings:
            su, sw = px(*q)
            d.ellipse([su - 6, sw - 6, su + 6, sw + 6], outline=(30, 190, 80), width=2)
        for q in rejected:
            ru, rw = px(*q)
            d.line([ru - 6, rw - 6, ru + 6, rw + 6], fill=(230, 50, 40), width=3)
            d.line([ru - 6, rw + 6, ru + 6, rw - 6], fill=(230, 50, 40), width=3)
        if photo is not None:
            pu, pw = px(*photo)
            star = [
                (pu + r * math.sin(k * math.pi / 5), pw - r * math.cos(k * math.pi / 5))
                for k, r in zip(range(10), [10, 4] * 5)
            ]
            d.polygon(star, fill=(255, 215, 0), outline=(0, 0, 0))
        d.polygon(
            [
                (u + 9 * math.cos(-heading - math.pi / 2 + s), w_ + 9 * math.sin(-heading - math.pi / 2 + s))
                for s in (0, 2.4, -2.4)
            ],
            fill=(40, 110, 240),
            outline=(255, 255, 255),
        )
        # legend + status
        ly = H - 80
        items = [
            ((40, 110, 240), '航迹'),
            ((30, 190, 80), '规划路径 / 云端认定目标'),
            ((230, 50, 40), '× 已排除干扰物'),
            ((255, 215, 0), '★ 拍照目标'),
        ]
        for k, (colour, text) in enumerate(items):
            x = LW + 10 + (k % 2) * 235
            yy = ly + (k // 2) * 22
            d.rectangle([x, yy + 5, x + 12, yy + 15], fill=colour)
            T.draw(d, (x + 18, yy), text, 14, (220, 220, 220))
        T.draw(
            d,
            (LW + 10, H - 34),
            f'刹车 {brakes} 次 · 重规划 {replans} 次（实时点云避障）',
            14,
            (180, 180, 180),
        )
        last = n == len(frames) - 1
        if last and result:
            ok = result.get('success')
            d.rectangle([0, H - 44, LW, H], fill=(20, 120, 50) if ok else (150, 30, 30))
            T.draw(
                d,
                (12, H - 36),
                f'评测结果：{"成功" if ok else "失败"}   用时 {result.get("sim_time_s")} s',
                22,
                (255, 255, 255),
            )
        nxt = frames[n + 1]['t'] if n + 1 < len(frames) else fr['t'] + 4.0 * a.speed
        repeat = max(1, round((nxt - fr['t']) * a.fps / a.speed))
        if end_hold:
            repeat += 2 * a.fps  # linger on the photo
            end_hold = 0
        frame = cv2.cvtColor(np.asarray(cv_), cv2.COLOR_RGB2BGR)
        for _ in range(repeat):
            vw.write(frame)
    vw.release()
    print(out, len(frames), 'records')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
