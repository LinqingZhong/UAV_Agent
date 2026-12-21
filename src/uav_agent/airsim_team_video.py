"""Review video of one recorded two-robot encirclement round (airsim_run encircle --record).

  python -m uav_agent.airsim_team_video REC_DIR [--out video.mp4] [--speed 1.5] [--title TEXT]
Layout (1600x900):
  top left     both drone cameras; the detected target car is outlined; during the formation hold the team stops
               requesting frames, so the last frame is shown dimmed
  bottom left  the current stage, each drone's planner state (goal slot, distance to it, range to the target, height,
               replans), the formation checks against the task's bands with the hold progress, and the decision log
  right        the LiDAR map built in flight (north up) with both tracks, each drone's current planned path and goal,
               the estimated target with its trail and velocity, the shared axis with the two slots, the required
               radius ring, and the angle between the drones seen from the target
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .airsim_video import Text

W, H = 1600, 900
LW = 960                                                    # left column width
CAM_W, CAM_H = 480, 270
COLORS = [(40, 110, 240), (225, 60, 170)]
LIGHT = [(150, 185, 250), (245, 160, 215)]
TARGET = (230, 50, 40)
FOV_DEG = 85.0
STAGES = {'takeoff': ('起飞', (110, 110, 120)),
          'map': ('全屋建图：两机共享 LiDAR 地图，各去最近且未被对方认领的未探索边界', (120, 90, 200)), 'search': ('搜索小车：两机原地 60° 步进转向找标记', (200, 140, 30)),
          'encircle': ('围捕：两机各自规划到共享轴两侧的槽位', (40, 110, 240)),
          'hold': ('编队保持：停取图像，按预测轨迹保持', (30, 160, 80))}


def dashed(d, a, b, fill, width=1, dash=8):
    length = math.dist(a, b)
    if length < 1:
        return
    n = int(length // dash)
    for k in range(0, n, 2):
        p = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
        q = (a[0] + (b[0] - a[0]) * min(n, k + 1) / n, a[1] + (b[1] - a[1]) * min(n, k + 1) / n)
        d.line([p, q], fill=fill, width=width)


def team_caption(e: dict) -> str | None:
    what = e.get('what')
    if what == 'airborne':
        return f"两机起飞到 {e.get('height_m', 0):.2f} m（高度带中间）"
    if what == 'target_found':
        x, y = e['xy']
        return f"检测到小车（OWLv2），视线交会 / LiDAR 地图定位 @({x:.1f}, {y:.1f}) → 开始围捕"
    if what == 'map_goal':
        g = e['goal']
        return f"{e['v']}：去未探索边界 @({g[0]:.1f}, {g[1]:.1f})（剩 {e['open_clusters']} 处边界）"
    if what == 'map_done':
        why = '没有剩余边界' if e.get('reason') == 'no_frontier_left' else '建图时间用完'
        seen = '，期间已看到小车' if e.get('target_seen') else ''
        return f"全屋建图完成（{why}）：{e['seconds']:.0f} s，已测 {e['mapped_m2']:.0f} m²{seen}"
    if what == 'target_confirmed':
        return f"{e['v']}：检测到疑似小车 → 云端确认是任务目标"
    if what == 'target_rejected':
        return f"{e['v']}：检测框被云端否认（不是目标），继续找"
    if what == 'search_move':
        g = e['goal']
        return f"{e['v']}：原地转一圈没看到 → 去新视点 @({g[0]:.1f}, {g[1]:.1f}) 继续找"
    if what == 'formation_hold':
        r = e.get('radii', [0, 0])
        return f"编队满足条件：半径 {r[0]:.2f} / {r[1]:.2f} m，夹角 {e.get('angle')}° → 停取图，按预测保持"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('rec', type=Path, help='the rec_* directory written by airsim_run encircle --record')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--speed', type=float, default=1.5)
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--title', default='real_uav_agent · 两机围捕')
    a = ap.parse_args(argv)
    rec_dir = a.rec
    frames = [json.loads(line) for line in open(rec_dir / 'frames.jsonl')]
    meta = json.loads((rec_dir / 'map_meta.json').read_text())
    result = json.loads((rec_dir / 'result.json').read_text()) if (rec_dir / 'result.json').exists() else {}
    names = meta.get('vehicles') or list(frames[0]['vehicles'])
    # episode time as the evaluator counts it (from the reset); older recordings: align the last record to the result
    if result.get('sim_start_s') is not None:
        sim0 = result['sim_start_s']
    elif result.get('sim_time_s') is not None:
        sim0 = frames[-1]['sim_s'] - result['sim_time_s']
    else:
        sim0 = frames[0]['sim_s']

    # map crop: everything seen plus both tracks, 1 m margin
    origin, cell = np.array(meta['origin']), meta['cell']
    last_map = next(f['map'] for f in reversed(frames) if f.get('map'))
    with np.load(rec_dir / 'maps' / last_map) as m:
        shape = tuple(m['shape'])
        seen = np.unpackbits(m['seen'])[:shape[0] * shape[1]].reshape(shape).astype(bool)
    ii, jj = np.nonzero(seen)
    track_x = [f['vehicles'][v]['pose'][0] for f in frames for v in names]
    track_y = [f['vehicles'][v]['pose'][1] for f in frames for v in names]
    xs = np.concatenate([origin[0] + (ii + 0.5) * cell, track_x])
    ys = np.concatenate([origin[1] + (jj + 0.5) * cell, track_y])
    x_lo, x_hi, y_lo, y_hi = xs.min() - 1, xs.max() + 1, ys.min() - 1, ys.max() + 1
    map_w, map_h = W - LW - 30, H - 110
    scale = min(map_w / (y_hi - y_lo), map_h / (x_hi - x_lo))
    mx0 = LW + 15 + (map_w - (y_hi - y_lo) * scale) / 2
    my0 = 40

    def px(x, y):                                           # north (x) up, west (y) left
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
        crop = img[max(0, i0):i1, max(0, j0):j1][::-1, ::-1]
        pil = Image.fromarray(np.ascontiguousarray(crop))
        return pil.resize((max(1, round(pil.width * cell * scale)), max(1, round(pil.height * cell * scale))), Image.NEAREST)

    T = Text()
    out = a.out or rec_dir / 'encircle_review.mp4'
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (W, H))
    cams: dict[str, Image.Image] = {}
    cam_stamp: dict[str, float] = {}
    base, log = None, []
    tracks = {v: [] for v in names}
    replans = {v: 0 for v in names}
    last_flight_log = {}
    met_since = None                                        # start of the current run of satisfied evaluator bands
    for n, fr in enumerate(frames):
        t = fr['sim_s'] - sim0
        team = fr.get('team') or {}
        for e in fr.get('team_events', []):
            text = team_caption(e)
            if text:
                log.append((t, text, (255, 255, 255), e.get('what')))
        for v, what in fr.get('flight_events_by', []):
            if what in ('replan', 'stuck_replan'):
                replans[v] = replans.get(v, 0) + 1
            if v in names and what in ('replan', 'brake', 'no_path') and t - last_flight_log.get((v, what), -9) > 3:
                last_flight_log[(v, what)] = t
                k = names.index(v)
                text = {'replan': '点云地图上路径被挡 → 重规划', 'brake': '前方出现障碍 → 刹车',
                        'no_path': '暂无可行路径，保持'}[what]
                log.append((t, f"{v}：{text}", LIGHT[k], what))
        for v, img in (fr.get('images') or {}).items():
            cams[v] = Image.open(rec_dir / 'frames' / img['file']).convert('RGB').resize((CAM_W, CAM_H))
            cam_stamp[v] = img['stamp']
        if fr.get('map'):
            base = map_image(fr['map'])
        for v in names:
            tracks[v].append(fr['vehicles'][v]['pose'][:2])

        cv_ = Image.new('RGB', (W, H), (22, 24, 28))
        d = ImageDraw.Draw(cv_)
        holding = team.get('holding', False)
        # ---- cameras
        for k, v in enumerate(names):
            x0 = k * CAM_W
            if v in cams:
                im = cams[v]
                if holding:
                    im = Image.blend(im, Image.new('RGB', im.size, (0, 0, 0)), 0.45)
                cv_.paste(im, (x0, 0))
                det = (team.get('detections') or {}).get(v)
                if det and det.get('quad') and abs((det.get('stamp') or 0) - cam_stamp.get(v, -1)) < 0.05:
                    quad = [(x0 + qx * CAM_W, qy * CAM_H) for qx, qy in det['quad']]
                    d.polygon(quad, outline=(60, 240, 90), width=3)
                    T.draw(d, (quad[0][0], max(30, quad[0][1] - 22)), '小车（检测）', 15, (60, 240, 90))
            d.rectangle([x0, 0, x0 + 150, 26], fill=(0, 0, 0))
            T.draw(d, (x0 + 6, 3), f'{v} 相机', 17, COLORS[k])
            if holding:
                T.draw(d, (x0 + 14, CAM_H - 34), '保持中：不取图像（避免拖慢仿真采样）', 16, (255, 220, 90))
        # ---- stage + status
        y = CAM_H + 10
        stage = 'hold' if holding else team.get('phase', 'takeoff')
        if any(fr['vehicles'][v]['phase'] != 'airborne' for v in names) and stage == 'search' and not team.get('target'):
            stage = 'takeoff' if t < 15 else stage
        label, colour = STAGES.get(stage, (stage, (120, 120, 120)))
        T.draw(d, (12, y), f"{a.title}    仿真时间 {t:5.1f} s    ×{a.speed:g} 回放", 19, (255, 255, 255))
        y += 30
        d.rounded_rectangle([12, y, LW - 12, y + 34], radius=8, fill=colour)
        T.draw(d, (24, y + 6), label, 19, (255, 255, 255))
        y += 46
        target = team.get('target')
        slots = team.get('slots')
        for k, v in enumerate(names):
            st = fr['vehicles'][v]
            p = st['pose']
            d.rectangle([14, y + 4, 28, y + 18], fill=COLORS[k])
            parts = [f"{v}"]
            # the team re-sends the slot every tick (the slot moves with the target), so the planner state is always
            # fresh; describe what the robot is doing instead
            speed = math.hypot(*st['velocity'][:2])
            if st.get('nav_state') == 'failed':
                state = '无可行路径'
            elif slots and stage not in ('search', 'map') and math.dist(p[:2], slots[k]) < 0.35:
                state = '已到槽位，跟随'
            elif stage == 'search':
                state = '原地转向找标记' if speed < 0.15 else '移动'
            elif stage == 'map':
                state = f'去未探索边界（{speed:.2f} m/s）' if speed >= 0.1 else '领取下一个边界'
            else:
                state = f'飞向槽位{k + 1}（{speed:.2f} m/s）' if speed >= 0.1 else '规划 / 转向'
            if slots and stage not in ('search', 'map'):
                parts.append(f"{state}，离槽位 {math.dist(p[:2], slots[k]):.2f} m")
            else:
                parts.append(state)
            if target:
                parts.append(f"距小车 {math.dist(p[:2], target['xy']):.2f} m")
            parts.append(f"高度 {p[2]:.2f} m")
            parts.append(f"重规划 {replans.get(v, 0)} 次")
            T.draw(d, (36, y), '   '.join(parts), 16, LIGHT[k])
            y += 26
        y += 6
        # formation checks
        params = team.get('params') or {}
        check = team.get('check')
        d.rounded_rectangle([12, y, LW - 12, y + 150], radius=8, outline=(70, 76, 88), width=1)
        T.draw(d, (24, y + 8), '编队条件（评测要求）', 16, (200, 200, 200))
        rows = []
        met = None
        if params and check:                                # the evaluator's bands (the agent waits for inner margins)
            lo, hi = params['radius_m']
            hlo, hhi = params['height_m']
            raw = {'radius': all(lo <= r <= hi for r in check['radii']), 'angle': check['angle_deg'] >= params['min_angle_deg'],
                   'height': all(hlo <= h <= hhi for h in check['heights']),
                   'marker': check['marker'] or holding}     # in the hold the evaluator's own frames see the marker
            check = {**check, **raw}
            met = all(raw.values())
        if met:
            met_since = t if met_since is None else met_since
        else:
            met_since = None
        if params:
            lo, hi = params['radius_m']
            hlo, hhi = params['height_m']
            rows = [('radius', f"两机到小车水平距离 {lo:g}–{hi:g} m",
                     ' / '.join(f'{r:.2f}' for r in check['radii']) + ' m' if check else '—'),
                    ('angle', f"两机相对小车夹角 ≥ {params['min_angle_deg']:g}°", f"{check['angle_deg']:.0f}°" if check else '—'),
                    ('height', f"离地高度 {hlo:g}–{hhi:g} m", ' / '.join(f'{h:.2f}' for h in check['heights']) + ' m' if check else '—'),
                    ('marker', '两机相机都看到小车', ('保持中由评测相机判定' if holding else '是') if check and check['marker']
                     else ('否' if check else '—'))]
        for k, (key, req, val) in enumerate(rows):
            yy = y + 34 + k * 24
            ok = bool(check and check.get(key))
            mark, mc = ('✓', (70, 220, 110)) if ok else (('✗', (240, 90, 80)) if check else ('·', (150, 150, 150)))
            T.draw(d, (28, yy), mark, 17, mc)
            T.draw(d, (52, yy), req, 16, (220, 220, 220))
            T.draw(d, (400, yy), val, 16, mc)
        # hold progress
        hold_s = params.get('hold_s', 3) if params else 3
        last = n == len(frames) - 1
        elapsed = min(hold_s, t - met_since) if met_since is not None else 0.0
        if last and result.get('success'):
            elapsed = hold_s                                # the evaluator confirmed the full hold
        bx0, by0, bx1 = 600, y + 40, LW - 30
        T.draw(d, (bx0, y + 8), f"连续满足条件 {elapsed:.1f} / {hold_s:g} s", 16, (200, 200, 200))
        d.rounded_rectangle([bx0, by0, bx1, by0 + 18], radius=9, fill=(50, 54, 62))
        if elapsed > 0:
            d.rounded_rectangle([bx0, by0, bx0 + (bx1 - bx0) * elapsed / hold_s, by0 + 18], radius=9, fill=(40, 190, 90))
        T.draw(d, (bx0, by0 + 28), 'agent 进入保持前再留余量：半径 ±0.2 m，夹角 +15°', 12, (150, 150, 150))
        y += 162
        # log
        lines = []
        for tt, text, colour, _ in log[-7:]:
            for line in T.wrap(f"{tt:5.1f}s  {text}", 15, LW - 30)[:2]:
                lines.append((line, colour))
        for line, colour in lines[-((H - y - 50) // 20):]:
            T.draw(d, (14, y), line, 15, colour)
            y += 20
        # ---- map
        T.draw(d, (LW + 15, 10), 'LiDAR 实时建图 + 两机规划（北向上）', 17, (255, 255, 255))
        if base is not None:
            cv_.paste(base, (int(round(mx0)), my0))
        overlay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        if target and params:
            cx, cy = px(*target['xy'])
            lo, hi = params['radius_m']
            od.ellipse([cx - hi * scale, cy - hi * scale, cx + hi * scale, cy + hi * scale], fill=(60, 200, 100, 55))
            od.ellipse([cx - lo * scale, cy - lo * scale, cx + lo * scale, cy + lo * scale], fill=(0, 0, 0, 0))
        for k, v in enumerate(names):                       # camera field of view
            st = fr['vehicles'][v]
            p, h = st['pose'], st['heading']
            span = math.radians(FOV_DEG / 2)
            wedge = [px(*p[:2])] + [px(p[0] + 1.6 * math.cos(h + s), p[1] + 1.6 * math.sin(h + s))
                                    for s in np.linspace(-span, span, 7)]
            od.polygon(wedge, fill=LIGHT[k] + (60,))
        cv_.paste(overlay, (0, 0), overlay)
        d = ImageDraw.Draw(cv_)
        if target and params:                               # ring edges (no fill on the inner disc)
            cx, cy = px(*target['xy'])
            for r in params['radius_m']:
                d.ellipse([cx - r * scale, cy - r * scale, cx + r * scale, cy + r * scale], outline=(60, 170, 90), width=1)
        for fx, fy, n in team.get('frontier') or []:     # open frontier clusters while mapping
            fu, fw = px(fx, fy)
            r = 3 + min(6, n / 6)
            d.ellipse([fu - r, fw - r, fu + r, fw + r], fill=(245, 165, 40), outline=(120, 70, 0))
        trail = team.get('trail') or []
        if len(trail) > 1:
            d.line([px(*q) for q in trail], fill=(240, 140, 130), width=2)
        for k, v in enumerate(names):
            if len(tracks[v]) > 1:
                d.line([px(*q) for q in tracks[v]], fill=COLORS[k], width=2)
        if target and team.get('axis') and stage not in ('search', 'map'):
            cx, cy = px(*target['xy'])
            ax, ay = team['axis']
            far = 3.2
            a_ = px(target['xy'][0] + far * ax, target['xy'][1] + far * ay)
            b_ = px(target['xy'][0] - far * ax, target['xy'][1] - far * ay)
            dashed(d, a_, b_, (120, 120, 130), 2)
        for k, v in enumerate(names):                       # planned paths and goals
            st = fr['vehicles'][v]
            p = st['pose']
            if st.get('path') and st.get('nav_state') not in ('arrived', None):
                d.line([px(*p[:2])] + [px(*q) for q in st['path']], fill=LIGHT[k], width=4)
            if st.get('goal') and st.get('nav_state') not in ('arrived', None):
                gu, gw = px(*st['goal'][:2])
                d.rectangle([gu - 5, gw - 5, gu + 5, gw + 5], outline=COLORS[k], width=2)
        if slots and stage not in ('search', 'map'):
            for k, q in enumerate(slots):
                su, sw = px(*q)
                d.ellipse([su - 10, sw - 10, su + 10, sw + 10], outline=COLORS[k], width=3)
                T.draw(d, (su + 12, sw - 10), f'槽位{k + 1}', 14, COLORS[k])
        if target:
            cx, cy = px(*target['xy'])
            vx, vy = target['vel']
            if math.hypot(vx, vy) > 0.05:
                tip = px(target['xy'][0] + vx * 2, target['xy'][1] + vy * 2)
                d.line([(cx, cy), tip], fill=TARGET, width=3)
            d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=TARGET, outline=(255, 255, 255), width=2)
            T.draw(d, (cx + 10, cy + 6), '小车（估计）', 14, TARGET)
            if check:                                       # lines target -> drones and the angle between them
                for k, v in enumerate(names):
                    dashed(d, (cx, cy), px(*fr['vehicles'][v]['pose'][:2]), COLORS[k], 1, 6)
                T.draw(d, (cx - 30, cy - 34), f"{check['angle_deg']:.0f}°", 17,
                       (70, 220, 110) if check.get('angle') else (240, 90, 80))
        for k, v in enumerate(names):                       # drones last, on top
            st = fr['vehicles'][v]
            u, w_ = px(*st['pose'][:2])
            h = st['heading']
            tri = [(u + 11 * math.cos(-h - math.pi / 2 + s), w_ + 11 * math.sin(-h - math.pi / 2 + s)) for s in (0, 2.4, -2.4)]
            d.polygon(tri, fill=COLORS[k], outline=(255, 255, 255))
            T.draw(d, (u + 12, w_ - 22), v.replace('Drone_', 'D'), 14, COLORS[k])
        # legend
        ly = H - 62
        items = [(COLORS[0], 'Drone_1 航迹 / 当前路径（浅色）'), (COLORS[1], 'Drone_2 航迹 / 当前路径（浅色）'),
                 (TARGET, '小车估计位置 / 轨迹 / 速度'), ((60, 170, 90), '要求半径环 1.5–2.5 m'),
                 ((120, 120, 130), '共享轴（虚线），圆圈=槽位'), ((245, 165, 40), '未探索边界（建图阶段）')]
        for k, (c, text) in enumerate(items):
            x = LW + 15 + (k % 2) * 310
            yy = ly + (k // 2) * 20
            d.rectangle([x, yy + 5, x + 12, yy + 15], fill=c)
            T.draw(d, (x + 18, yy), text, 13, (210, 210, 210))
        if last and result:
            ok = result.get('success')
            d.rectangle([0, H - 48, LW, H], fill=(20, 120, 50) if ok else (150, 30, 30))
            T.draw(d, (14, H - 40), f"评测结果：{'成功' if ok else '失败'}   用时 {result.get('sim_time_s')} s", 23, (255, 255, 255))
        nxt = frames[n + 1]['sim_s'] - sim0 if n + 1 < len(frames) else t + 3.0 * a.speed
        repeat = max(1, round((nxt - t) * a.fps / a.speed))
        frame = cv2.cvtColor(np.asarray(cv_), cv2.COLOR_RGB2BGR)
        for _ in range(repeat):
            vw.write(frame)
    vw.release()
    print(out, len(frames), 'records')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
