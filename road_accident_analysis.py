

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


OUTPUT_DIR   = r"C:\Users\sande\Videos\Project_Outputs"
DATASET_PATH = r"C:\Users\sande\Videos\accident prediction\india_road_accidents.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

BG     = '#0A0E1A'
PANEL  = '#111827'
CARD   = '#1C2333'
ACCENT = '#FF4D4D'
GOLD   = '#FFB347'
CYAN   = '#00D4FF'
GREEN  = '#39FF14'
MUTED  = '#8892A4'
WHITE  = '#F0F4FF'
PURPLE = '#9B59B6'
PINK   = '#FF69B4'

CMAP_HEAT = LinearSegmentedColormap.from_list('heat', ['#1C2333', '#FF4D4D', '#FFB347'])

plt.rcParams.update({
    'figure.facecolor'  : BG,
    'axes.facecolor'    : PANEL,
    'axes.edgecolor'    : '#2A3550',
    'axes.labelcolor'   : MUTED,
    'xtick.color'       : MUTED,
    'ytick.color'       : MUTED,
    'text.color'        : WHITE,
    'grid.color'        : '#1E2B45',
    'grid.linewidth'    : 0.5,
    'font.family'       : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
})

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path

def styled_title(ax, title, subtitle=None):
    ax.set_title(title, fontsize=14, fontweight='bold', color=WHITE, pad=14,
                 path_effects=[pe.withStroke(linewidth=3, foreground=BG)])
    if subtitle:
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes,
                ha='center', fontsize=9, color=MUTED)


def generate_dataset(N=5000):
    states = {
        'Uttar Pradesh': 0.14, 'Tamil Nadu': 0.12, 'Maharashtra': 0.11,
        'Madhya Pradesh': 0.10, 'Karnataka': 0.09, 'Rajasthan': 0.08,
        'Andhra Pradesh': 0.07, 'Gujarat': 0.07, 'Telangana': 0.06,
        'West Bengal': 0.06, 'Bihar': 0.05, 'Delhi': 0.05
    }
    road_types      = ['National Highway', 'State Highway', 'City Road', 'Rural Road', 'Expressway']
    road_weights    = [0.32, 0.25, 0.22, 0.14, 0.07]
    weather_list    = ['Clear', 'Fog/Mist', 'Rainy', 'Hail/Sleet', 'Dust Storm', 'Cloudy']
    weather_weights = [0.48, 0.17, 0.18, 0.04, 0.05, 0.08]
    light_list      = ['Daylight', 'Night - Lit', 'Night - Unlit', 'Dawn/Dusk']
    light_weights   = [0.42, 0.25, 0.27, 0.06]
    cause_list = [
        'Over Speeding', 'Drunk Driving', 'Jumping Red Light',
        'Wrong Side Driving', 'Distracted Driving', 'Tailgating',
        'Lane Cutting', 'Vehicle Failure', 'Road Condition', 'Fatigue'
    ]
    cause_weights = [0.28, 0.13, 0.11, 0.10, 0.14, 0.06, 0.07, 0.05, 0.04, 0.02]

    hour_probs_raw = np.array([
        0.8, 0.5, 0.4, 0.3, 0.4, 0.8,
        1.5, 3.5, 5.0, 4.0, 3.5, 3.8,
        4.5, 3.8, 3.2, 3.5, 4.0, 5.5,
        5.8, 4.5, 3.5, 2.5, 1.8, 1.2
    ])
    hour_probs    = hour_probs_raw / hour_probs_raw.sum()
    month_raw     = [0.07, 0.07, 0.07, 0.06, 0.07, 0.08,
                     0.09, 0.09, 0.10, 0.09, 0.08, 0.07]
    month_weights = [w / sum(month_raw) for w in month_raw]
    day_list      = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    day_weights   = [0.13, 0.12, 0.12, 0.13, 0.15, 0.19, 0.16]

    speed_limits_map = {
        'National Highway': (80, 100), 'State Highway': (60, 80),
        'City Road': (40, 60), 'Rural Road': (50, 70), 'Expressway': (100, 120)
    }

    def gen_speed(road_type, cause):
        lo, hi = speed_limits_map[road_type]
        base = np.random.uniform(lo * 0.6, hi * 1.5)
        if cause == 'Over Speeding':
            base = np.random.uniform(hi, hi * 1.8)
        return round(base, 1)

    def gen_severity(speed, weather, hour, cause):
        score = 0
        score += min(speed / 30, 4)
        if weather in ['Fog/Mist', 'Rainy', 'Hail/Sleet']:
            score += 1.5
        if hour in range(22, 24) or hour in range(0, 5):
            score += 1.2
        if cause in ['Drunk Driving', 'Over Speeding', 'Jumping Red Light']:
            score += 1.5
        score += np.random.normal(0, 0.8)
        if score > 7:   return 'Fatal'
        elif score > 4: return 'Grievous Injury'
        elif score > 2: return 'Minor Injury'
        else:           return 'Property Damage'

    state_l   = np.random.choice(list(states.keys()), N, p=list(states.values()))
    road_l    = np.random.choice(road_types,   N, p=road_weights)
    weather_l = np.random.choice(weather_list, N, p=weather_weights)
    light_l   = np.random.choice(light_list,   N, p=light_weights)
    cause_l   = np.random.choice(cause_list,   N, p=cause_weights)
    hour_l    = np.random.choice(range(24),    N, p=hour_probs)
    month_l   = np.random.choice(range(1, 13), N, p=month_weights)
    day_l     = np.random.choice(day_list,     N, p=day_weights)
    year_l    = np.random.choice([2019,2020,2021,2022,2023], N, p=[0.15,0.15,0.20,0.25,0.25])

    speed_l    = [gen_speed(road_l[i], cause_l[i]) for i in range(N)]
    severity_l = [gen_severity(speed_l[i], weather_l[i], hour_l[i], cause_l[i]) for i in range(N)]

    fatalities, injuries, vehicles = [], [], []
    for sev in severity_l:
        if sev == 'Fatal':
            fatalities.append(np.random.randint(1, 5))
            injuries.append(np.random.randint(0, 8))
        elif sev == 'Grievous Injury':
            fatalities.append(0)
            injuries.append(np.random.randint(1, 6))
        elif sev == 'Minor Injury':
            fatalities.append(0)
            injuries.append(np.random.randint(1, 3))
        else:
            fatalities.append(0)
            injuries.append(0)
        vehicles.append(np.random.randint(1, 4))

    return pd.DataFrame({
        'Year': year_l, 'Month': month_l, 'Day_of_Week': day_l,
        'Hour': hour_l, 'State': state_l, 'Road_Type': road_l,
        'Weather': weather_l, 'Light_Condition': light_l, 'Cause': cause_l,
        'Speed_at_Accident': speed_l,
        'Speed_Limit': [speed_limits_map[r][1] for r in road_l],
        'Severity': severity_l,
        'Fatalities': fatalities, 'Injuries': injuries,
        'Vehicles_Involved': vehicles
    })


if os.path.isfile(DATASET_PATH):
    print(f"Loading dataset: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
else:
    print("Dataset not found – generating synthetic data …")
    df = generate_dataset(5000)

# Derived columns
df['Overspeed_Ratio'] = df['Speed_at_Accident'] / df['Speed_Limit']
df['Is_Overspeed']    = df['Overspeed_Ratio'] > 1.0
df['Is_Night']        = df['Hour'].apply(lambda h: h >= 21 or h <= 5)

N = len(df)
print(f"Records: {N:,}  |  Fatal: {(df['Severity']=='Fatal').sum():,}")



hourly = (df.groupby('Hour')
          .agg(Total_Accidents=('Hour','count'),
               Fatal_Accidents=('Severity', lambda x:(x=='Fatal').sum()),
               Avg_Speed=('Speed_at_Accident','mean'),
               Total_Deaths=('Fatalities','sum'))
          .reset_index())
hourly['Fatality_Rate'] = hourly['Fatal_Accidents'] / hourly['Total_Accidents'] * 100

road_speed = (df.groupby('Road_Type')
              .agg(Total=('Road_Type','count'),
                   Overspeed_Count=('Is_Overspeed','sum'),
                   Avg_Overspeed_Ratio=('Overspeed_Ratio','mean'),
                   Fatal=('Severity', lambda x:(x=='Fatal').sum()))
              .reset_index())
road_speed['Overspeed_Pct'] = road_speed['Overspeed_Count'] / road_speed['Total'] * 100

weather_agg = (df.groupby('Weather')
               .agg(Count=('Weather','count'),
                    Fatal=('Severity', lambda x:(x=='Fatal').sum()),
                    Injuries=('Injuries','sum'),
                    Avg_Speed=('Speed_at_Accident','mean'))
               .reset_index())
weather_agg['Fatal_Pct'] = weather_agg['Fatal'] / weather_agg['Count'] * 100

state_agg = (df.groupby('State')
             .agg(Accidents=('State','count'),
                  Deaths=('Fatalities','sum'),
                  Injuries=('Injuries','sum'))
             .reset_index()
             .sort_values('Accidents', ascending=False))
state_agg['Death_Rate'] = state_agg['Deaths'] / state_agg['Accidents'] * 100

cause_agg = (df.groupby('Cause')
             .agg(Count=('Cause','count'),
                  Fatal=('Severity', lambda x:(x=='Fatal').sum()),
                  Deaths=('Fatalities','sum'))
             .reset_index()
             .sort_values('Count', ascending=False))
cause_agg['Fatal_Pct'] = cause_agg['Fatal'] / cause_agg['Count'] * 100

monthly = (df.groupby(['Year','Month'])
           .agg(Accidents=('Month','count'))
           .reset_index())

dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
day_agg = (df.groupby('Day_of_Week')
           .agg(Count=('Day_of_Week','count'),
                Fatal=('Severity', lambda x:(x=='Fatal').sum()))
           .reindex(dow_order).reset_index())
day_agg['Fatal_Pct'] = day_agg['Fatal'] / day_agg['Count'] * 100

severity_order = ['Fatal', 'Grievous Injury', 'Minor Injury', 'Property Damage']

pivot_light = df.groupby(['Light_Condition','Severity']).size().unstack(fill_value=0)
pivot_light = pivot_light.reindex(columns=[c for c in severity_order if c in pivot_light.columns])
pivot_pct   = pivot_light.div(pivot_light.sum(axis=1), axis=0) * 100

road_sev = df.groupby(['Road_Type','Severity']).size().unstack(fill_value=0)
road_sev = road_sev.reindex(columns=[c for c in severity_order if c in road_sev.columns])
road_sev_pct = road_sev.div(road_sev.sum(axis=1), axis=0) * 100

vehicle_sev = df.groupby('Vehicles_Involved')['Severity'].apply(
    lambda x: (x=='Fatal').sum()/len(x)*100).reset_index()
vehicle_sev.columns = ['Vehicles_Involved','Fatal_Pct']

night_df  = df[df['Is_Night']]
day_df    = df[~df['Is_Night']]
cause_nd  = pd.DataFrame({
    'Cause'    : cause_agg['Cause'],
    'Night_Pct': [night_df[night_df['Cause']==c].shape[0] /
                  max(df[df['Cause']==c].shape[0], 1) * 100 for c in cause_agg['Cause']],
    'Day_Pct'  : [day_df[day_df['Cause']==c].shape[0] /
                  max(df[df['Cause']==c].shape[0], 1) * 100 for c in cause_agg['Cause']]
})

year_agg = (df.groupby('Year')
            .agg(Accidents=('Year','count'),
                 Deaths=('Fatalities','sum'),
                 Injuries=('Injuries','sum'))
            .reset_index())

print("\nGenerating individual PNG charts …\n")

# Chart 1 - KPI 

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.patch.set_facecolor(BG)
fig.suptitle('INDIA ROAD ACCIDENT ANALYSIS  ·  KEY PERFORMANCE INDICATORS',
             fontsize=14, fontweight='bold', color=WHITE, y=1.01,
             path_effects=[pe.withStroke(linewidth=3, foreground=BG)])

kpi_items = [
    (f"{N:,}",                                         "Total Accidents",    CYAN,   "🚗"),
    (f"{df['Fatalities'].sum():,}",                    "Total Fatalities",   ACCENT, "💀"),
    (f"{df['Injuries'].sum():,}",                      "Total Injuries",     GOLD,   "🏥"),
    (f"{(df['Severity']=='Fatal').sum()/N*100:.1f}%",  "Overall Fatal Rate", PURPLE, "⚠️"),
]
for ax, (val, lbl, col, ico) in zip(axes, kpi_items):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(2.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.65, f'{ico}  {val}', ha='center', va='center',
            fontsize=26, fontweight='bold', color=col, transform=ax.transAxes,
            path_effects=[pe.withStroke(linewidth=3, foreground='black')])
    ax.text(0.5, 0.30, lbl, ha='center', va='center',
            fontsize=11, color=MUTED, transform=ax.transAxes)

fig.tight_layout(pad=2)
save(fig, '01_kpi_summary.png')


# Chart 2 - Hourly Accident Count + Fatality Rate
fig, ax = plt.subplots(figsize=(16, 6))
bar_col = [ACCENT if h in [7,8,17,18,19,20,22,23,0,1] else CYAN for h in hourly['Hour']]
ax.bar(hourly['Hour'], hourly['Total_Accidents'], color=bar_col, width=0.7, zorder=3, alpha=0.9)
ax2 = ax.twinx()
ax2.plot(hourly['Hour'], hourly['Fatality_Rate'], color=GOLD, lw=2.5, marker='o', ms=5, zorder=4)
ax2.set_ylabel('Fatality Rate (%)', color=GOLD, fontsize=10)
ax2.tick_params(colors=GOLD)
ax2.set_facecolor('none')
ax2.spines['right'].set_color(GOLD)
for h in [8, 18, 22]:
    row = hourly[hourly['Hour']==h].iloc[0]
    ax.annotate(f"Peak\n{int(row['Total_Accidents'])}",
                xy=(h, row['Total_Accidents']), xytext=(h, row['Total_Accidents']+35),
                ha='center', color=ACCENT, fontsize=8,
                arrowprops=dict(arrowstyle='->', color=ACCENT, lw=1.2))
styled_title(ax, 'MOST DANGEROUS DRIVING HOURS',
             'Accident Count per Hour vs Fatality Rate (2019–2023)')
ax.set_xlabel('Hour of Day (24h)', fontsize=10)
ax.set_ylabel('Number of Accidents', color=CYAN, fontsize=10)
ax.set_xticks(range(24))
ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, fontsize=8)
ax.grid(axis='y', alpha=0.3)
handles = [mpatches.Patch(color=ACCENT, label='High-Risk Hours'),
           mpatches.Patch(color=CYAN,   label='Normal Hours'),
           plt.Line2D([0],[0], color=GOLD, lw=2, marker='o', label='Fatality Rate %')]
ax.legend(handles=handles, loc='upper left', facecolor=CARD, labelcolor=WHITE, fontsize=9)
fig.tight_layout()
save(fig, '02_hourly_accidents.png')


# Chart 03 – Overspeed by Road Type

fig, ax = plt.subplots(figsize=(12, 6))
rs = road_speed.sort_values('Overspeed_Pct', ascending=True)
colors_r = [ACCENT if p>50 else GOLD if p>35 else CYAN for p in rs['Overspeed_Pct']]
bars = ax.barh(rs['Road_Type'], rs['Overspeed_Pct'], color=colors_r, height=0.55, zorder=3)
for bar, val, avg in zip(bars, rs['Overspeed_Pct'], rs['Avg_Overspeed_Ratio']):
    ax.text(bar.get_width()+0.8, bar.get_y()+bar.get_height()/2,
            f'{val:.1f}%  (avg ratio: {avg:.2f}×)',
            va='center', color=WHITE, fontsize=9, fontweight='bold')
ax.axvline(50, color=ACCENT, lw=1.2, linestyle='--', alpha=0.6, label='50% threshold')
styled_title(ax, 'OVERSPEED ACCIDENTS BY ROAD TYPE',
             '% of accidents where vehicle exceeded speed limit')
ax.set_xlabel('Overspeed Accident Percentage (%)', fontsize=10)
ax.set_xlim(0, 90)
ax.grid(axis='x', alpha=0.3)
ax.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)
fig.tight_layout()
save(fig, '03_overspeed_road_type.png')


# Chart 04 – Weather Impact On Accidents and Fatalities 

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.patch.set_facecolor(BG)

wa = weather_agg.sort_values('Fatal_Pct', ascending=False)
x  = np.arange(len(wa))

ax = axes[0]
ax.set_facecolor(PANEL)
ax.bar(x-0.2, wa['Count'],  width=0.35, color=CYAN,   alpha=0.85, label='Total Accidents', zorder=3)
ax_tw = ax.twinx()
ax_tw.bar(x+0.2, wa['Fatal_Pct'], width=0.35, color=ACCENT, alpha=0.85, label='Fatal %', zorder=3)
ax_tw.set_ylabel('Fatality Rate (%)', color=ACCENT, fontsize=10)
ax_tw.tick_params(colors=ACCENT)
ax_tw.set_facecolor('none')
ax.set_xticks(x); ax.set_xticklabels(wa['Weather'], rotation=15, fontsize=9)
ax.set_ylabel('Accident Count', color=CYAN, fontsize=10)
styled_title(ax, 'WEATHER vs ACCIDENTS & FATALITY RATE')
ax.grid(axis='y', alpha=0.3)
ax.legend(handles=[mpatches.Patch(color=CYAN, label='Total Accidents'),
                   mpatches.Patch(color=ACCENT, label='Fatality %')],
          facecolor=CARD, labelcolor=WHITE, fontsize=9)

# Right: average speed per weather
ax2 = axes[1]
ax2.set_facecolor(PANEL)
wa2 = weather_agg.sort_values('Avg_Speed', ascending=True)
spd_colors = [ACCENT if s > wa2['Avg_Speed'].mean()+5 else GOLD if s > wa2['Avg_Speed'].mean() else CYAN
              for s in wa2['Avg_Speed']]
bars2 = ax2.barh(wa2['Weather'], wa2['Avg_Speed'], color=spd_colors, height=0.5, zorder=3)
for bar, val in zip(bars2, wa2['Avg_Speed']):
    ax2.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
             f'{val:.1f} km/h', va='center', color=WHITE, fontsize=9)
ax2.axvline(wa2['Avg_Speed'].mean(), color=WHITE, lw=1.5, linestyle='--',
            label=f"Mean: {wa2['Avg_Speed'].mean():.1f} km/h")
styled_title(ax2, 'AVERAGE SPEED AT ACCIDENT BY WEATHER')
ax2.set_xlabel('Avg Speed (km/h)', fontsize=10)
ax2.grid(axis='x', alpha=0.3)
ax2.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=2.5)
save(fig, '04_weather_analysis.png')


# Chart 05 – Accident Causes : Count, Fatality Rate & Deaths

fig, axes = plt.subplots(1, 2, figsize=(17, 7))
fig.patch.set_facecolor(BG)

ca = cause_agg.sort_values('Count', ascending=True)
cause_palette = {'Over Speeding': ACCENT, 'Drunk Driving': GOLD,
                 'Jumping Red Light': PURPLE, 'Distracted Driving': PINK}
bar_col_c = [cause_palette.get(c, CYAN) for c in ca['Cause']]

ax = axes[0]
ax.set_facecolor(PANEL)
bars = ax.barh(ca['Cause'], ca['Count'], color=bar_col_c, height=0.6, zorder=3)
for bar, cnt, fp in zip(bars, ca['Count'], ca['Fatal_Pct']):
    ax.text(bar.get_width()+8, bar.get_y()+bar.get_height()/2,
            f'{cnt}  |  {fp:.0f}% fatal', va='center', color=WHITE, fontsize=8.5)
styled_title(ax, 'ACCIDENT CAUSES — COUNT & FATALITY RATE',
             'Bar length = total accidents; label shows % that were fatal')
ax.set_xlabel('Number of Accidents', fontsize=10)
ax.set_xlim(0, max(ca['Count'])*1.5)
ax.grid(axis='x', alpha=0.3)

# Right: scatter — count vs fatal_pct bubble = deaths
ax2 = axes[1]
ax2.set_facecolor(PANEL)
scatter_colors = [cause_palette.get(c, CYAN) for c in cause_agg['Cause']]
scatter = ax2.scatter(cause_agg['Count'], cause_agg['Fatal_Pct'],
                      s=cause_agg['Deaths']*2, c=scatter_colors,
                      alpha=0.85, edgecolors=WHITE, linewidth=0.7, zorder=3)
for _, row in cause_agg.iterrows():
    ax2.annotate(row['Cause'], (row['Count'], row['Fatal_Pct']),
                 textcoords='offset points', xytext=(6, 4),
                 fontsize=8, color=WHITE)
styled_title(ax2, 'CAUSE: COUNT vs FATAL RATE vs TOTAL DEATHS',
             'Bubble size = total deaths from that cause')
ax2.set_xlabel('Number of Accidents', fontsize=10)
ax2.set_ylabel('Fatality Rate (%)', fontsize=10)
ax2.grid(alpha=0.3)

fig.tight_layout(pad=2.5)
save(fig, '05_cause_analysis.png')


# CHART 06 – SEVERITY DISTRIBUTION (DONUT + STACKED BAR)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.patch.set_facecolor(BG)
sev_colors = [ACCENT, GOLD, CYAN, GREEN]

sev_counts = df['Severity'].value_counts().reindex(severity_order).fillna(0)

ax = axes[0]
ax.set_facecolor(PANEL)
wedges, texts, autotexts = ax.pie(
    sev_counts.values, labels=sev_counts.index,
    colors=sev_colors[:len(sev_counts)],
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(width=0.62, edgecolor=BG, linewidth=2.5),
    textprops={'color': WHITE, 'fontsize': 10})
for at in autotexts:
    at.set_color(BG); at.set_fontweight('bold'); at.set_fontsize(9)
ax.set_title('OVERALL SEVERITY SPLIT', fontsize=13, fontweight='bold',
             color=WHITE, pad=14)
# centre annotation
ax.text(0, 0, f'{N:,}\nAccidents', ha='center', va='center',
        fontsize=11, fontweight='bold', color=WHITE)

# Right: stacked bar by road type
ax2 = axes[1]
ax2.set_facecolor(PANEL)
road_sev_pct2 = road_sev_pct.copy()
bottoms = np.zeros(len(road_sev_pct2))
for i, (col, sev) in enumerate(zip(sev_colors, road_sev_pct2.columns)):
    vals = road_sev_pct2[sev].values
    bars = ax2.bar(road_sev_pct2.index, vals, bottom=bottoms,
                   color=col, label=sev, width=0.55, zorder=3,
                   edgecolor=BG, linewidth=0.8)
    for rect, v, b in zip(bars, vals, bottoms):
        if v > 5:
            ax2.text(rect.get_x()+rect.get_width()/2, b+v/2,
                     f'{v:.0f}%', ha='center', va='center',
                     fontsize=8, fontweight='bold', color=BG)
    bottoms += vals
styled_title(ax2, 'SEVERITY BY ROAD TYPE (%)',
             "100% stacked — each segment = share of that road type's accidents")
ax2.set_xlabel('Road Type', fontsize=10)
ax2.set_ylabel('Percentage (%)', fontsize=10)
ax2.set_xticklabels(road_sev_pct2.index, rotation=15, fontsize=8.5)
ax2.set_ylim(0, 105)
ax2.legend(loc='upper right', facecolor=CARD, labelcolor=WHITE, fontsize=9)
ax2.grid(axis='y', alpha=0.3)

fig.tight_layout(pad=2.5)
save(fig, '06_severity_distribution.png')


# CHART 07 – TOP STATES: ACCIDENTS, DEATHS & DEATH RATE

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor(BG)

top_states = state_agg.head(10)

ax = axes[0]
ax.set_facecolor(PANEL)
y_pos = np.arange(len(top_states))
ax.barh(y_pos, top_states['Accidents'][::-1], color=CYAN, height=0.5, zorder=3, label='Accidents')
ax.barh(y_pos, top_states['Deaths'][::-1],    color=ACCENT, height=0.3, zorder=4, label='Deaths', alpha=0.9)
for i, (acc, dth) in enumerate(zip(top_states['Accidents'][::-1], top_states['Deaths'][::-1])):
    ax.text(acc+5, i, str(acc), va='center', color=WHITE, fontsize=8)
ax.set_yticks(y_pos)
ax.set_yticklabels(top_states['State'][::-1].values, fontsize=9)
styled_title(ax, 'TOP 10 STATES — ACCIDENTS vs DEATHS')
ax.set_xlabel('Count', fontsize=10)
ax.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)
ax.grid(axis='x', alpha=0.3)

# Right: death rate per accident
ax2 = axes[1]
ax2.set_facecolor(PANEL)
top_dr = state_agg.sort_values('Death_Rate', ascending=True).tail(10)
bar_col_dr = [ACCENT if v > top_dr['Death_Rate'].mean()+1 else GOLD for v in top_dr['Death_Rate']]
bars2 = ax2.barh(top_dr['State'], top_dr['Death_Rate'],
                 color=bar_col_dr, height=0.5, zorder=3)
ax2.axvline(top_dr['Death_Rate'].mean(), color=WHITE, lw=1.5, linestyle='--',
            label=f"Mean: {top_dr['Death_Rate'].mean():.1f}%")
for bar, val in zip(bars2, top_dr['Death_Rate']):
    ax2.text(bar.get_width()+0.05, bar.get_y()+bar.get_height()/2,
             f'{val:.1f}%', va='center', color=WHITE, fontsize=8.5)
styled_title(ax2, 'DEATH RATE PER STATE (%)',
             'Deaths per 100 accidents in that state')
ax2.set_xlabel('Death Rate (%)', fontsize=10)
ax2.grid(axis='x', alpha=0.3)
ax2.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=2.5)
save(fig, '07_state_analysis.png')


# CHART 08 – MONTHLY TREND BY YEAR

fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.patch.set_facecolor(BG)

year_colors = {2019:'#8892A4', 2020:ACCENT, 2021:CYAN, 2022:GOLD, 2023:GREEN}
month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

ax = axes[0]
ax.set_facecolor(PANEL)
for yr, grp in monthly.groupby('Year'):
    lw = 3 if yr == 2023 else 1.8
    ax.plot(grp['Month'], grp['Accidents'], marker='o', ms=5, lw=lw,
            color=year_colors.get(yr, WHITE), label=str(yr), zorder=3)
    # annotate peak month
    peak = grp.loc[grp['Accidents'].idxmax()]
    ax.annotate(f"{int(peak['Accidents'])}",
                xy=(peak['Month'], peak['Accidents']),
                xytext=(peak['Month'], peak['Accidents']+5),
                ha='center', fontsize=7, color=year_colors.get(yr, WHITE))
styled_title(ax, 'MONTHLY ACCIDENT TREND BY YEAR',
             'Line chart — each year overlaid for seasonal pattern comparison')
ax.set_ylabel('Accidents per Month', fontsize=10)
ax.set_xticks(range(1,13)); ax.set_xticklabels(month_labels)
ax.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9, loc='upper left')
ax.grid(alpha=0.3)

# Bottom: annual totals bar
ax2 = axes[1]
ax2.set_facecolor(PANEL)
bar_col_y = [year_colors.get(y, CYAN) for y in year_agg['Year']]
bars2 = ax2.bar(year_agg['Year'], year_agg['Accidents'], color=bar_col_y, width=0.55, zorder=3)
ax2b = ax2.twinx()
ax2b.plot(year_agg['Year'], year_agg['Deaths'], color=ACCENT, marker='D', ms=7, lw=2.5,
          label='Total Deaths', zorder=4)
ax2b.set_ylabel('Total Deaths', color=ACCENT, fontsize=10)
ax2b.tick_params(colors=ACCENT)
ax2b.set_facecolor('none')
ax2b.spines['right'].set_color(ACCENT)
for bar, val in zip(bars2, year_agg['Accidents']):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+10, str(val),
             ha='center', color=WHITE, fontsize=9, fontweight='bold')
styled_title(ax2, 'ANNUAL ACCIDENTS vs TOTAL DEATHS', 'Year-on-year comparison')
ax2.set_ylabel('Total Accidents', color=CYAN, fontsize=10)
ax2.set_xlabel('Year', fontsize=10)
ax2.grid(axis='y', alpha=0.3)
ax2b.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=3)
save(fig, '08_monthly_trend.png')


# CHART 09 – DAY OF WEEK ANALYSIS
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.patch.set_facecolor(BG)

bar_col_d = [ACCENT if d in ['Saturday','Sunday','Friday'] else CYAN for d in day_agg['Day_of_Week']]

ax = axes[0]
ax.set_facecolor(PANEL)
bars = ax.bar(range(7), day_agg['Count'], color=bar_col_d, width=0.6, zorder=3)
for bar, val in zip(bars, day_agg['Count']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+8, str(val),
            ha='center', color=WHITE, fontsize=9, fontweight='bold')
ax.set_xticks(range(7))
ax.set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], fontsize=10)
styled_title(ax, 'ACCIDENTS BY DAY OF WEEK')
ax.set_ylabel('Accident Count', fontsize=10)
ax.grid(axis='y', alpha=0.3)
ax.legend(handles=[mpatches.Patch(color=ACCENT, label='High-Risk Days'),
                   mpatches.Patch(color=CYAN,   label='Weekdays')],
          facecolor=CARD, labelcolor=WHITE, fontsize=9)

ax2 = axes[1]
ax2.set_facecolor(PANEL)
fp_colors = [ACCENT if v > day_agg['Fatal_Pct'].mean() else GOLD for v in day_agg['Fatal_Pct']]
bars2 = ax2.bar(range(7), day_agg['Fatal_Pct'], color=fp_colors, width=0.6, zorder=3)
ax2.axhline(day_agg['Fatal_Pct'].mean(), color=WHITE, lw=1.5, linestyle='--',
            label=f"Mean: {day_agg['Fatal_Pct'].mean():.1f}%")
for bar, val in zip(bars2, day_agg['Fatal_Pct']):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
             f'{val:.1f}%', ha='center', color=WHITE, fontsize=9, fontweight='bold')
ax2.set_xticks(range(7))
ax2.set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], fontsize=10)
styled_title(ax2, 'FATALITY RATE BY DAY OF WEEK (%)')
ax2.set_ylabel('Fatality Rate (%)', fontsize=10)
ax2.grid(axis='y', alpha=0.3)
ax2.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=2.5)
save(fig, '09_day_of_week.png')


# CHART 10 – SPEED DISTRIBUTION BY ROAD TYPE

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor(BG)

road_palette = dict(zip(df['Road_Type'].unique(),
                        [ACCENT, GOLD, CYAN, GREEN, PURPLE]))

ax = axes[0]
ax.set_facecolor(PANEL)
for rt in df['Road_Type'].unique():
    data_rt = df[df['Road_Type']==rt]['Speed_at_Accident']
    ax.hist(data_rt, bins=35, alpha=0.55, label=rt,
            color=road_palette.get(rt, WHITE), density=True, histtype='stepfilled')
mean_spd = df['Speed_at_Accident'].mean()
ax.axvline(mean_spd, color=WHITE, lw=2, linestyle='--',
           label=f'Overall Mean: {mean_spd:.0f} km/h')
styled_title(ax, 'SPEED DISTRIBUTION BY ROAD TYPE',
             'Overlapping histograms — normalized density')
ax.set_xlabel('Speed at Accident (km/h)', fontsize=10)
ax.set_ylabel('Density', fontsize=10)
ax.legend(facecolor=CARD, labelcolor=WHITE, fontsize=8.5, loc='upper right')
ax.grid(alpha=0.3)

# Right: box-plot by severity
ax2 = axes[1]
ax2.set_facecolor(PANEL)
sev_speed_data = [df[df['Severity']==s]['Speed_at_Accident'].values for s in severity_order]
bp = ax2.boxplot(sev_speed_data, patch_artist=True, widths=0.55,
                 medianprops=dict(color=WHITE, lw=2),
                 whiskerprops=dict(color=MUTED, lw=1.2),
                 capprops=dict(color=MUTED, lw=1.2),
                 flierprops=dict(marker='o', markerfacecolor=MUTED, markersize=3, alpha=0.4))
for patch, col in zip(bp['boxes'], sev_colors):
    patch.set_facecolor(col); patch.set_alpha(0.75)
ax2.set_xticklabels(severity_order, rotation=12, fontsize=9)
styled_title(ax2, 'SPEED DISTRIBUTION BY SEVERITY',
             'Box-and-whisker — does higher speed → worse outcome?')
ax2.set_ylabel('Speed at Accident (km/h)', fontsize=10)
ax2.grid(axis='y', alpha=0.3)

fig.tight_layout(pad=2.5)
save(fig, '10_speed_analysis.png')


# CHART 11 – LIGHT CONDITION vs SEVERITY HEATMAP

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor(BG)

ax = axes[0]
ax.set_facecolor(PANEL)
sns.heatmap(pivot_pct, ax=ax, cmap=CMAP_HEAT, annot=True, fmt='.1f',
            annot_kws={'size':10, 'color':'white', 'weight':'bold'},
            linewidths=0.6, linecolor=BG,
            cbar_kws={'shrink':0.85, 'label':'% share'})
styled_title(ax, 'LIGHT CONDITION vs ACCIDENT SEVERITY (%)',
             'Row = light condition | Column = severity | Value = % of row total')
ax.set_xlabel('Severity Category', fontsize=10)
ax.set_ylabel('Light Condition', fontsize=10)
ax.tick_params(axis='x', rotation=20)

# Right: light condition count bar
ax2 = axes[1]
ax2.set_facecolor(PANEL)
light_counts = df['Light_Condition'].value_counts()
fatal_by_light = df[df['Severity']=='Fatal']['Light_Condition'].value_counts()
light_df = pd.DataFrame({'Total': light_counts, 'Fatal': fatal_by_light}).fillna(0)
light_df['Fatal_Pct'] = light_df['Fatal'] / light_df['Total'] * 100
light_df = light_df.sort_values('Total', ascending=True)
bar_col_l = [ACCENT if fp > light_df['Fatal_Pct'].mean() else CYAN for fp in light_df['Fatal_Pct']]
ax2.barh(light_df.index, light_df['Total'], color=bar_col_l, height=0.5, zorder=3)
ax2b = ax2.twiny()
ax2b.plot(light_df['Fatal_Pct'], light_df.index, 's--', color=GOLD,
          ms=7, lw=1.8, label='Fatal %', zorder=4)
ax2b.set_xlabel('Fatality Rate (%)', color=GOLD, fontsize=10)
ax2b.tick_params(colors=GOLD)
ax2b.set_facecolor('none')
for i, (t, f) in enumerate(zip(light_df['Total'], light_df['Fatal_Pct'])):
    ax2.text(t+5, i, f'{t}  |  {f:.1f}% fatal', va='center', color=WHITE, fontsize=8.5)
styled_title(ax2, 'ACCIDENTS & FATALITY RATE BY LIGHT CONDITION')
ax2.set_xlabel('Total Accidents', fontsize=10)
ax2.grid(axis='x', alpha=0.3)
ax2b.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=2.5)
save(fig, '11_light_condition.png')


# CHART 12 – NIGHT vs DAY DEEP DIVE

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(BG)

# Left: night vs day pie comparison
for idx, (label, subset, col) in enumerate([
    ('DAY\n(06:00–20:59)', day_df, CYAN),
    ('NIGHT\n(21:00–05:59)', night_df, PURPLE)
]):
    ax_pie = axes[idx]
    ax_pie.set_facecolor(PANEL)
    sc = subset['Severity'].value_counts().reindex(severity_order).fillna(0)
    wedges, texts, autotexts = ax_pie.pie(
        sc.values, labels=sc.index, colors=sev_colors[:len(sc)],
        autopct='%1.1f%%', startangle=90,
        wedgeprops=dict(width=0.6, edgecolor=BG, linewidth=2),
        textprops={'color': WHITE, 'fontsize': 9})
    for at in autotexts:
        at.set_color(BG); at.set_fontweight('bold'); at.set_fontsize(8)
    ax_pie.set_title(f'{label}\nn={len(subset):,}', fontsize=11,
                     fontweight='bold', color=col, pad=10)

# Right: cause split night vs day grouped bar
ax3 = axes[2]
ax3.set_facecolor(PANEL)
cn  = cause_nd.sort_values('Night_Pct', ascending=False)
x3  = np.arange(len(cn))
ax3.bar(x3-0.2, cn['Night_Pct'], width=0.35, color=PURPLE, alpha=0.85,
        label='Night %', zorder=3)
ax3.bar(x3+0.2, cn['Day_Pct'],   width=0.35, color=CYAN,   alpha=0.85,
        label='Day %',   zorder=3)
ax3.set_xticks(x3)
ax3.set_xticklabels(cn['Cause'], rotation=30, ha='right', fontsize=8.5)
styled_title(ax3, 'CAUSE: NIGHT vs DAY SHARE (%)',
             "What % of each cause's accidents happened at night vs day")
ax3.set_ylabel('Share (%)', fontsize=10)
ax3.grid(axis='y', alpha=0.3)
ax3.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=2.5)
save(fig, '12_night_vs_day.png')


# CHART 13 – VEHICLES INVOLVED vs FATALITY RISK

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor(BG)

ax = axes[0]
ax.set_facecolor(PANEL)
vc = df['Vehicles_Involved'].value_counts().sort_index()
bar_col_v = [ACCENT if v > 1 else CYAN for v in vc.index]
bars = ax.bar(vc.index, vc.values, color=bar_col_v, width=0.55, zorder=3)
for bar, val in zip(bars, vc.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+10, str(val),
            ha='center', color=WHITE, fontsize=9, fontweight='bold')
styled_title(ax, 'ACCIDENTS BY NUMBER OF VEHICLES INVOLVED')
ax.set_xlabel('Vehicles Involved', fontsize=10)
ax.set_ylabel('Number of Accidents', fontsize=10)
ax.set_xticks(vc.index)
ax.grid(axis='y', alpha=0.3)

ax2 = axes[1]
ax2.set_facecolor(PANEL)
fp_colors_v = [ACCENT if v > vehicle_sev['Fatal_Pct'].mean() else GOLD
               for v in vehicle_sev['Fatal_Pct']]
bars2 = ax2.bar(vehicle_sev['Vehicles_Involved'], vehicle_sev['Fatal_Pct'],
                color=fp_colors_v, width=0.55, zorder=3)
ax2.axhline(vehicle_sev['Fatal_Pct'].mean(), color=WHITE, lw=1.5, linestyle='--',
            label=f"Mean: {vehicle_sev['Fatal_Pct'].mean():.1f}%")
for bar, val in zip(bars2, vehicle_sev['Fatal_Pct']):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
             f'{val:.1f}%', ha='center', color=WHITE, fontsize=9, fontweight='bold')
styled_title(ax2, 'FATALITY RATE vs VEHICLES INVOLVED (%)',
             'Does a higher vehicle count increase fatal probability?')
ax2.set_xlabel('Vehicles Involved', fontsize=10)
ax2.set_ylabel('Fatality Rate (%)', fontsize=10)
ax2.set_xticks(vehicle_sev['Vehicles_Involved'])
ax2.grid(axis='y', alpha=0.3)
ax2.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)

fig.tight_layout(pad=2.5)
save(fig, '13_vehicles_analysis.png')


# CHART 14 – OVERSPEED RATIO DEEP DIVE

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor(BG)

ax = axes[0]
ax.set_facecolor(PANEL)
over  = df[df['Is_Overspeed']]['Overspeed_Ratio']
under = df[~df['Is_Overspeed']]['Overspeed_Ratio']
ax.hist(under, bins=40, color=CYAN,  alpha=0.7, density=True,
        histtype='stepfilled', label=f'Within Limit  n={len(under):,}')
ax.hist(over,  bins=40, color=ACCENT, alpha=0.7, density=True,
        histtype='stepfilled', label=f'Over Limit  n={len(over):,}')
ax.axvline(1.0, color=WHITE, lw=2, linestyle='--', label='Speed Limit = 1.0×')
styled_title(ax, 'OVERSPEED RATIO DISTRIBUTION',
             'Ratio = accident speed ÷ road speed limit')
ax.set_xlabel('Overspeed Ratio (1.0 = at limit)', fontsize=10)
ax.set_ylabel('Density', fontsize=10)
ax.legend(facecolor=CARD, labelcolor=WHITE, fontsize=9)
ax.grid(alpha=0.3)

ax2 = axes[1]
ax2.set_facecolor(PANEL)
bins_r = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 999]
labels_r = ['<0.5×','0.5–0.75×','0.75–1.0×','1.0–1.25×','1.25–1.5×','1.5–2.0×','>2.0×']
df['Speed_Bin'] = pd.cut(df['Overspeed_Ratio'], bins=bins_r, labels=labels_r)
bin_fatal = (df.groupby('Speed_Bin', observed=True)['Severity']
             .apply(lambda x: (x=='Fatal').sum()/len(x)*100)
             .reset_index())
bin_fatal.columns = ['Speed_Bin','Fatal_Pct']
bar_col_sb = [ACCENT if v > 20 else GOLD if v > 12 else CYAN for v in bin_fatal['Fatal_Pct']]
bars2 = ax2.bar(range(len(bin_fatal)), bin_fatal['Fatal_Pct'],
                color=bar_col_sb, width=0.6, zorder=3)
for bar, val in zip(bars2, bin_fatal['Fatal_Pct']):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f'{val:.1f}%', ha='center', color=WHITE, fontsize=9, fontweight='bold')
ax2.set_xticks(range(len(bin_fatal)))
ax2.set_xticklabels(bin_fatal['Speed_Bin'], rotation=20, fontsize=9)
styled_title(ax2, 'FATALITY RATE BY SPEED RATIO BIN',
             'Does exceeding limit more → higher mortality?')
ax2.set_ylabel('Fatality Rate (%)', fontsize=10)
ax2.set_xlabel('Speed Ratio Category', fontsize=10)
ax2.grid(axis='y', alpha=0.3)

fig.tight_layout(pad=2.5)
save(fig, '14_overspeed_analysis.png')


# CHART 15 – CORRELATION HEATMAP (numeric features)

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_facecolor(PANEL)

df_corr = df.copy()
df_corr['Is_Fatal']     = (df_corr['Severity'] == 'Fatal').astype(int)
df_corr['Is_Grievous']  = (df_corr['Severity'] == 'Grievous Injury').astype(int)
df_corr['Is_Overspeed_int'] = df_corr['Is_Overspeed'].astype(int)
df_corr['Is_Night_int'] = df_corr['Is_Night'].astype(int)

num_cols = ['Speed_at_Accident','Speed_Limit','Overspeed_Ratio',
            'Fatalities','Injuries','Vehicles_Involved','Hour','Month',
            'Is_Fatal','Is_Overspeed_int','Is_Night_int']
corr_matrix = df_corr[num_cols].corr()

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
cmap_corr = LinearSegmentedColormap.from_list('corr', ['#00D4FF','#0A0E1A','#FF4D4D'])
sns.heatmap(corr_matrix, ax=ax, mask=mask, cmap=cmap_corr,
            annot=True, fmt='.2f', center=0, vmin=-1, vmax=1,
            annot_kws={'size':8.5, 'weight':'bold'},
            linewidths=0.5, linecolor=BG,
            cbar_kws={'shrink':0.8, 'label':'Pearson r'})
styled_title(ax, 'FEATURE CORRELATION HEATMAP',
             'Pearson r — lower triangle only | Blue=negative, Red=positive')
ax.tick_params(axis='x', rotation=30)
ax.tick_params(axis='y', rotation=0)
fig.tight_layout()
save(fig, '15_correlation_heatmap.png')


# EXPORT CSV

csv_path = os.path.join(OUTPUT_DIR, 'india_road_accidents_processed.csv')
df.to_csv(csv_path, index=False)
print(f"\n CSV exported: {csv_path}")


# Key insights report

top_hour       = hourly.loc[hourly['Total_Accidents'].idxmax()]
top_fatal_hour = hourly.loc[hourly['Fatality_Rate'].idxmax()]
top_over_road  = road_speed.sort_values('Overspeed_Pct', ascending=False).iloc[0]
top_weather    = weather_agg.sort_values('Fatal_Pct', ascending=False).iloc[0]
top_cause      = cause_agg.iloc[0]
top_state      = state_agg.iloc[0]
night_fatal    = night_df['Severity'].value_counts(normalize=True).get('Fatal', 0) * 100
day_fatal      = day_df['Severity'].value_counts(normalize=True).get('Fatal', 0) * 100
overspeed_pct  = df['Is_Overspeed'].mean() * 100
deadliest_day  = day_agg.loc[day_agg['Fatal_Pct'].idxmax(), 'Day_of_Week']
deadliest_dow_fp = day_agg['Fatal_Pct'].max()
safest_weather = weather_agg.sort_values('Fatal_Pct').iloc[0]
rush_acc       = df[df['Hour'].isin([7,8,17,18,19])].shape[0]
rush_pct       = rush_acc / N * 100

print("\n")
print("=" * 70)
print("  INDIA ROAD ACCIDENT ANALYSIS — FULL INSIGHTS REPORT")
print("  Dataset: {:,} records | Years: 2019–2023".format(N))
print("=" * 70)

print("\n── OVERVIEW ─────────────────────────────────────────────────────────")
print(f"  Total Accidents      : {N:,}")
print(f"  Total Fatalities     : {df['Fatalities'].sum():,}")
print(f"  Total Injuries       : {df['Injuries'].sum():,}")
print(f"  Overall Fatal Rate   : {(df['Severity']=='Fatal').sum()/N*100:.2f}%")
print(f"  Avg Speed at Crash   : {df['Speed_at_Accident'].mean():.1f} km/h")
print(f"  Overspeed Accidents  : {overspeed_pct:.1f}% of all accidents")

print("\n── TEMPORAL PATTERNS ────────────────────────────────────────────────")
print(f"  Busiest Hour         : {int(top_hour['Hour']):02d}:00  "
      f"({int(top_hour['Total_Accidents'])} accidents)")
print(f"  Highest Fatality Hr  : {int(top_fatal_hour['Hour']):02d}:00  "
      f"({top_fatal_hour['Fatality_Rate']:.1f}% fatal rate)")
print(f"  Rush-Hour Accidents  : {rush_acc:,}  ({rush_pct:.1f}% of total)")
print(f"  Deadliest Day        : {deadliest_day}  ({deadliest_dow_fp:.1f}% fatality rate)")
print(f"  Peak Month           : Month {df['Month'].value_counts().idxmax()} "
      f"({df['Month'].value_counts().max()} accidents)")
print(f"  Night vs Day Fatal   : Night = {night_fatal:.1f}%  |  Day = {day_fatal:.1f}%")
print(f"  Night is {night_fatal/max(day_fatal,0.01):.2f}× more lethal per accident")

print("\n── SPEED & ROAD TYPE ────────────────────────────────────────────────")
print(f"  Most Overspeed Road  : {top_over_road['Road_Type']}  "
      f"({top_over_road['Overspeed_Pct']:.1f}% of accidents involved overspeed)")
print(f"  Avg Overspeed Ratio  : {df['Overspeed_Ratio'].mean():.3f}×  "
      f"(values >1.0 = exceeded limit)")
for _, r in road_speed.sort_values('Overspeed_Pct', ascending=False).iterrows():
    print(f"    {r['Road_Type']:<22}: {r['Overspeed_Pct']:.1f}% overspeed  "
          f"|  avg ratio {r['Avg_Overspeed_Ratio']:.2f}×")

print("\n── WEATHER IMPACT ───────────────────────────────────────────────────")
print(f"  Deadliest Weather    : {top_weather['Weather']}  "
      f"({top_weather['Fatal_Pct']:.1f}% fatality rate)")
print(f"  Safest Weather       : {safest_weather['Weather']}  "
      f"({safest_weather['Fatal_Pct']:.1f}% fatality rate)")
for _, r in weather_agg.sort_values('Fatal_Pct', ascending=False).iterrows():
    print(f"    {r['Weather']:<14}: {r['Count']:>5} accidents | "
          f"{r['Fatal_Pct']:.1f}% fatal | avg speed {r['Avg_Speed']:.0f} km/h")

print("\n── CAUSES OF ACCIDENTS ──────────────────────────────────────────────")
print(f"  #1 Cause             : {top_cause['Cause']}  "
      f"({top_cause['Count']} accidents, {top_cause['Fatal_Pct']:.1f}% fatal)")
for _, r in cause_agg.sort_values('Count', ascending=False).iterrows():
    print(f"    {r['Cause']:<22}: {r['Count']:>5} accidents | "
          f"{r['Fatal_Pct']:.1f}% fatal | {r['Deaths']} deaths")

print("\n── STATE ANALYSIS ───────────────────────────────────────────────────")
print(f"  Most Accidents       : {top_state['State']}  "
      f"({top_state['Accidents']} accidents, {top_state['Deaths']} deaths)")
for _, r in state_agg.iterrows():
    print(f"    {r['State']:<18}: {r['Accidents']:>5} accidents | "
          f"{r['Deaths']:>4} deaths | {r['Death_Rate']:.1f}% death rate")

print("\n── SEVERITY BREAKDOWN ───────────────────────────────────────────────")
for sev in severity_order:
    cnt = (df['Severity']==sev).sum()
    pct = cnt / N * 100
    print(f"    {sev:<20}: {cnt:>5}  ({pct:.1f}%)")

print("\n── VEHICLE COUNT IMPACT ─────────────────────────────────────────────")
for _, r in vehicle_sev.iterrows():
    cnt = df[df['Vehicles_Involved']==r['Vehicles_Involved']].shape[0]
    print(f"    {int(r['Vehicles_Involved'])} vehicle(s)  : "
          f"{cnt:>5} accidents | {r['Fatal_Pct']:.1f}% fatal rate")

print("\n── LIGHT CONDITION ANALYSIS ─────────────────────────────────────────")
light_counts2 = df.groupby('Light_Condition').agg(
    Count=('Light_Condition','count'),
    Fatal=('Severity', lambda x:(x=='Fatal').sum())
).reset_index()
light_counts2['Fatal_Pct'] = light_counts2['Fatal']/light_counts2['Count']*100
for _, r in light_counts2.sort_values('Fatal_Pct', ascending=False).iterrows():
    print(f"    {r['Light_Condition']:<18}: {r['Count']:>5} accidents | "
          f"{r['Fatal_Pct']:.1f}% fatal")

print("\n── TOP 5 CORRELATIONS WITH FATALITY ─────────────────────────────────")
corr_with_fatal = corr_matrix['Is_Fatal'].drop('Is_Fatal').abs().sort_values(ascending=False)
for feat, val in corr_with_fatal.head(5).items():
    direction = '+' if corr_matrix.loc[feat,'Is_Fatal'] > 0 else '−'
    print(f"    {feat:<25}: r = {direction}{val:.4f}")

print("\n── KEY RECOMMENDATIONS ──────────────────────────────────────────────")
print("  1. TARGET 17:00–19:00 & 07:00–08:00 for enforcement — peak accident windows\n")
print("  2. Expressways & National Highways need stricter speed camera deployment\n")
print(f"  3. Night patrols critical — night fatality rate ({night_fatal:.1f}%) "
      f"vs day ({day_fatal:.1f}%)\n")
print(f"  4. Over-Speeding (#{top_cause['Cause']} = #1 cause) awareness campaigns needed\n")
print("  5. Fog/Mist conditions show highest fatality — mandatory speed advisories\n")
print(f"  6. Weekend enforcement on {deadliest_day} — highest fatality-rate day\n")
print(f"  7. {top_state['State']} needs highest resource allocation\n")

print("\n" + "=" * 70)
print(f"  15 PNG charts + 1 CSV saved to:\n  {OUTPUT_DIR}")
print("=" * 70)
