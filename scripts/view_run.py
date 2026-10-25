import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

run = sys.argv[1] if len(sys.argv) > 1 else 'run_01'
d = os.path.expanduser(f'~/sensor_data/{run}')
df = pd.read_csv(os.path.join(d, 'sensors.csv'))
meta = json.load(open(os.path.join(d, 'meta.json')))
t = df['t'] - df['t'].iloc[0]
has_gt = 'gt_x' in df.columns

lid_cols = [c for c in df.columns if c.startswith('lidar_')]
cam_cols = [c for c in df.columns if c.startswith('d435_')]
cam_centre = cam_cols[int(round(-meta['d435_scan']['angle_min'] / meta['d435_scan']['angle_increment']))]

print(f'Run: {run} | {len(df)} rows | {t.iloc[-1]:.1f} s | {len(df.columns)} columns')


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return np.sqrt(np.mean((a[ok] - b[ok]) ** 2)) if ok.any() else float('nan')


if has_gt:
    print('\n--- Error vs ground truth (RMSE, metres) ---')
    print(f'LiDAR (all rays):      {rmse(df[lid_cols].values, df[["gt_" + c for c in lid_cols]].values):.4f}')
    print(f'D435 slice (all rays): {rmse(df[cam_cols].values, df[["gt_" + c for c in cam_cols]].values):.4f}')
    for side in ('left', 'right'):
        print(f'Ultrasonic {side:5s} raw:  {rmse(df[f"us_{side}_raw"], df[f"gt_us_{side}"]):.4f}   '
              f'filtered: {rmse(df[f"us_{side}_filt"], df[f"gt_us_{side}"]):.4f}')

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle(f'Sensor run: {run}')

a = ax[0, 0]
a.plot(df['odom_x'], df['odom_y'], label='odometry')
a.set_title('Robot path')
a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.axis('equal'); a.legend()

a = ax[0, 1]
a.plot(t, df['lidar_000'], label='LiDAR front (0°)')
a.plot(t, df[cam_centre], label='D435 centre (0°)')
if has_gt:
    a.plot(t, df['gt_lidar_000'], 'k--', label='ground truth')
a.set_title('Distance straight ahead')
a.set_xlabel('time (s)'); a.set_ylabel('distance (m)'); a.legend()

a = ax[1, 0]
a.plot(t, df['us_left_raw'], alpha=0.6, label='left raw')
a.plot(t, df['us_left_filt'], label='left filtered')
a.plot(t, df['us_right_raw'], alpha=0.6, label='right raw')
a.plot(t, df['us_right_filt'], label='right filtered')
a.set_title('Ultrasonic sensors')
a.set_xlabel('time (s)'); a.set_ylabel('distance (m)'); a.legend()

a = ax[1, 1]
i = len(df) // 2
ang = meta['lidar']['angle_min'] + np.arange(len(lid_cols)) * meta['lidar']['angle_increment']
r = df[lid_cols].iloc[i].values.astype(float)
a.scatter(r * np.cos(ang), r * np.sin(ang), s=6, label='LiDAR')
m = meta.get('mounts', {})
off_x = m.get('d435', {}).get('x', 0.0) - m.get('lidar', {}).get('x', 0.0)
cang = meta['d435_scan']['angle_min'] + np.arange(len(cam_cols)) * meta['d435_scan']['angle_increment']
cr = df[cam_cols].iloc[i].values.astype(float)
a.scatter(cr * np.cos(cang) + off_x, cr * np.sin(cang), s=6, label='D435 slice')
a.plot(0, 0, 'r^', markersize=12, label='LiDAR position')
a.set_title(f'One snapshot (t = {t.iloc[i]:.1f} s), top view, front = +x')
a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.axis('equal'); a.legend()

plt.tight_layout()
out = os.path.join(d, 'overview.png')
plt.savefig(out, dpi=120)
print(f'\nSaved plot: {out}')

frames_dir = os.path.join(d, 'frames')
frames = sorted(f for f in os.listdir(frames_dir) if f.endswith('_depth.npy')) if os.path.isdir(frames_dir) else []
if frames:
    mid = frames[len(frames) // 2].replace('_depth.npy', '')
    fig2, ax2 = plt.subplots(1, 2, figsize=(14, 4.5))
    rgb_path = os.path.join(frames_dir, mid + '_rgb.npy')
    if os.path.exists(rgb_path):
        ax2[0].imshow(np.load(rgb_path)); ax2[0].set_title(f'D435 colour (frame {mid})')
    im = ax2[1].imshow(np.load(os.path.join(frames_dir, mid + '_depth.npy')), cmap='viridis')
    ax2[1].set_title('D435 depth (m)'); fig2.colorbar(im, ax=ax2[1])
    for x in ax2:
        x.axis('off')
plt.show()
