# Auto-extracted from wbc_spraychart.ipynb

# %% Cell 1
!pip install baseball-field-viz -q

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline

from baseball_field_viz import transform_coords, draw_field, spraychart, draw_strike_zone, pitch_zone_chart

print("baseball-field-viz ready")

# %% Cell 2
from glob import glob

def load(name):
    return pd.read_csv(glob(f"/kaggle/input/**/{name}", recursive=True)[0], low_memory=False)

df = load("statcast_batters.csv")

print(f"Statcast records : {len(df):,}")
print(f"Countries        : {df['country_name'].nunique()}")
print(f"Players          : {df['player_name'].nunique()}")
print(f"Batted balls     : {df['hc_x'].notna().sum():,}")
print()

hit_events = ['home_run', 'double', 'triple', 'single']
hits_by_country = (
    df[df['events'].isin(hit_events)]
    .groupby('country_name')
    .size()
    .sort_values(ascending=False)
)
print("Hits by country:")
print(hits_by_country.to_string())

# Batted balls with their direction: 0 degrees = straight to center field, negative = left field side.
# "Pulled" = more than 15 degrees towards the batter's own side (left field for a right-handed batter).
balls = transform_coords(df[df['hc_x'].notna()])
balls['angle'] = np.degrees(np.arctan2(balls['x'], balls['y']))
balls['pulled'] = np.where(balls['stand'] == 'R', balls['angle'] < -15, balls['angle'] > 15)

def directions(d):
    return pd.Series({
        'n': len(d),
        'left %': (d['angle'] < -15).mean() * 100,
        'center %': (d['angle'].abs() <= 15).mean() * 100,
        'right %': (d['angle'] > 15).mean() * 100,
        'pulled %': d['pulled'].mean() * 100,
        'by left-handed batters %': (d['stand'] == 'L').mean() * 100,
    }).round(1)

# %% Cell 3
hits = balls[balls['events'].isin(hit_events)]
hit_style = [('single', 'Single', '#1f5fa8'), ('double', 'Double', '#7b2d8b'),
             ('triple', 'Triple', '#111111'), ('home_run', 'Home run', '#d62728')]

fig, ax = plt.subplots(figsize=(12, 12))
draw_field(ax)
for event, label, color in hit_style:
    d = hits[hits['events'] == event]
    ax.scatter(d['x'], d['y'], color=color, alpha=0.3, s=8, label=f"{label} ({len(d):,})")

ax.set_xlim(-400, 400)
ax.set_ylim(-50, 520)
ax.set_aspect('equal')
ax.set_xlabel("X (feet)")
ax.set_ylabel("Y (feet)")
ax.set_title("WBC 2026 roster players: hits in the MLB regular seasons 2024-2025", fontsize=14)
for h in ax.legend(loc='upper right', fontsize=10, markerscale=3).legend_handles:
    h.set_alpha(1)
plt.tight_layout()
plt.show()

print("Direction of the hits by country:")
print(hits.groupby('country_name')[['angle', 'pulled', 'stand']].apply(directions).sort_values('n', ascending=False).to_string())

# %% Cell 4
top_countries = ['USA', 'Dominican Republic', 'Venezuela', 'Japan']

fig, axs = plt.subplots(2, 2, figsize=(16, 14))

for ax, country in zip(axs.flat, top_countries):
    df_ct = balls[balls['country_name'] == country]

    draw_field(ax)
    sns.kdeplot(
        data=df_ct, x='x', y='y', ax=ax,
        fill=True, alpha=0.6, cmap='Reds', levels=8,
        clip=((-350, 350), (0, 500)),
        bw_adjust=0.7,
        thresh=0.1,
    )
    ax.set_xlim(-350, 350)
    ax.set_ylim(-50, 500)
    ax.set_title(f"{country}  (n={len(df_ct):,})", fontsize=13)

plt.suptitle("WBC 2026 roster players: where batted balls went (MLB 2024-2025)", fontsize=16, y=1.01)
plt.tight_layout()
plt.show()

print(balls[balls['country_name'].isin(top_countries)].groupby('country_name')[['angle', 'pulled', 'stand']].apply(directions).loc[top_countries].to_string())

# %% Cell 5
df_jpn_t = balls[balls['country_name'] == 'Japan']

hits_jpn = df_jpn_t[df_jpn_t['events'].isin(hit_events)]
outs_jpn = df_jpn_t[~df_jpn_t['events'].isin(hit_events)]

fig, axs = plt.subplots(1, 2, figsize=(16, 8))

draw_field(axs[0])
sns.kdeplot(
    data=hits_jpn, x='x', y='y', ax=axs[0],
    cmap='Reds', fill=True, alpha=0.6, levels=8,
    clip=((-350, 350), (0, 500)), bw_adjust=0.7, thresh=0.1,
)
axs[0].set_xlim(-350, 350)
axs[0].set_ylim(-50, 500)
axs[0].set_title(f"Japan — Hits Heatmap  (n={len(hits_jpn)})", fontsize=13)

draw_field(axs[1])
sns.kdeplot(
    data=outs_jpn, x='x', y='y', ax=axs[1],
    cmap='Blues', fill=True, alpha=0.6, levels=8,
    clip=((-350, 350), (0, 500)), bw_adjust=0.7, thresh=0.1,
)
axs[1].set_xlim(-350, 350)
axs[1].set_ylim(-50, 500)
axs[1].set_title(f"Japan — Outs Heatmap  (n={len(outs_jpn)})", fontsize=13)

plt.suptitle("Japan (Ohtani, Suzuki, Yoshida): batted balls in MLB 2024-2025", fontsize=15)
plt.tight_layout()
plt.show()

# %% Cell 6
hr_counts = (
    df[df['events'] == 'home_run']
    .groupby('country_name')
    .size()
    .sort_values(ascending=False)
    .head(5)
)
top5_hr_countries = hr_counts.index.tolist()

fig, axs = plt.subplots(2, 3, figsize=(18, 12))
axs.flat[5].set_visible(False)

for ax, country in zip(axs.flat, top5_hr_countries):
    df_c = balls[(balls['country_name'] == country) & (balls['events'] == 'home_run')]
    n = len(df_c)
    spraychart(ax, df_c, color_by='events', title=f"{country}\n({n} HR)")
    ax.set_xlim(-400, 400)
    ax.set_ylim(-50, 520)
    ax.set_aspect('equal')
    # remove legend for compact display
    ax.get_legend().remove()

plt.suptitle("WBC 2026 roster players: home runs in the MLB regular seasons 2024-2025", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()

hr = balls[balls['events'] == 'home_run']
print(hr[hr['country_name'].isin(top5_hr_countries)].groupby('country_name')[['angle', 'pulled', 'stand']].apply(directions).loc[top5_hr_countries].to_string())
print(f"All countries: {hr['pulled'].mean():.0%} of the home runs were pulled")

# %% Cell 7
# --- draw_strike_zone demo ---
fig, axs = plt.subplots(1, 2, figsize=(12, 6))
for ax, (inches, label) in zip(axs, [(73, "Batter of 6'1\""), (79, "Batter of 6'7\"")]):
    sz_t, sz_b = 0.535 * inches / 12, 0.27 * inches / 12
    draw_strike_zone(ax, sz_top=sz_t, sz_bot=sz_b)
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(0, 5.5); ax.set_aspect('equal')
    ax.set_xlabel("plate_x (ft)"); ax.set_ylabel("plate_z (ft)")
    ax.set_title(f"{label}\n(sz_top={sz_t:.2f}, sz_bot={sz_b:.2f})")
plt.suptitle("draw_strike_zone()", fontsize=14)
plt.tight_layout()
plt.show()

# --- pitch_zone_chart: one subplot per pitch type ---
df_p = load("statcast_pitchers.csv")
jpn_p = df_p[df_p['country_name'] == 'Japan']

top_pitcher = jpn_p['player_name'].value_counts().index[0]
df_one = jpn_p[jpn_p['player_name'] == top_pitcher]

pitch_counts = df_one['pitch_type'].value_counts()
pitch_types = pitch_counts[pitch_counts >= 100].index.tolist()  # too few pitches give no usable density
print(f"Pitcher: {top_pitcher}  (total {len(df_one):,} pitches)")
print(pitch_counts.to_string())

ncols = min(len(pitch_types), 3)
nrows = (len(pitch_types) + ncols - 1) // ncols
fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 5))
axs_flat = list(np.atleast_1d(axs).flat)

for ax, pt in zip(axs_flat, pitch_types):
    df_pt = df_one[df_one['pitch_type'] == pt]
    pitch_zone_chart(ax, df_pt, title=f"{pt}  (n={len(df_pt)})")

for ax in axs_flat[len(pitch_types):]:
    ax.set_visible(False)

plt.suptitle(f"{top_pitcher} — Pitch Location by Type", fontsize=14)
plt.tight_layout()
plt.show()
