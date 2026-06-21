import numpy as np
import matplotlib
matplotlib.use('TkAgg')   # or 'Qt5Agg' if you have PyQt5
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from numba import njit
import time

# ====================================================
# Parameters
# ====================================================
n_particles = 400
box_width, box_height = 10.0, 6.0
profile_nbins = 50

brownian_strength = 0.05
drift_strength = 0.008
particle_radius = 0.05
repulsion_strength = 0.05

# Wall push (repulsion) parameters
wall_k = 0.02           # strength
wall_range = 0.3        # range (absolute, tuned by slider)

# Small epsilon for cation reinsertion
tiny_eps = 0.02 * (box_width / profile_nbins)

# Diffusion
nbins = 60
D_a = 0.010
D_c = 0.006
smooth_kernel = np.array([1, 2, 3, 2, 1], dtype=float)
smooth_kernel /= smooth_kernel.sum()

# Particle setup
n_cations = n_particles // 2
n_anions = n_particles - n_cations
x = np.random.rand(n_particles) * box_width
y = np.random.rand(n_particles) * box_height
species = np.array([1]*n_cations + [-1]*n_anions)  # 1=cation, -1=anion

# Electric field toggle
field_on = [False]

# ====================================================
# Physics functions
# ====================================================
@njit
def apply_repulsion(x, y, n_particles, particle_radius, repulsion_strength):
    for i in range(n_particles):
        for j in range(i+1, n_particles):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            dist2 = dx*dx + dy*dy
            if dist2 < particle_radius**2 and dist2 > 0:
                dist = np.sqrt(dist2)
                overlap = particle_radius - dist
                push = repulsion_strength * overlap / dist
                x[i] += dx * push
                y[i] += dy * push
                x[j] -= dx * push
                y[j] -= dy * push

def smooth1d_edge(arr, kernel):
    pad = kernel.size // 2
    padded = np.pad(arr, pad, mode='edge')
    return np.convolve(padded, kernel, mode='same')[pad:-pad]

def density_push(x_all, mask, box_width, nbins, kernel, gain):
    if gain == 0.0:
        return np.zeros_like(x_all)
    bins = np.linspace(0, box_width, nbins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    counts, _ = np.histogram(x_all[mask], bins=bins)
    smooth = smooth1d_edge(counts, kernel)
    dx_bin = centers[1] - centers[0]
    grad = np.gradient(smooth, dx_bin)
    grad_all = np.interp(x_all, centers, grad, left=grad[0], right=grad[-1])
    v = np.zeros_like(x_all)
    v[mask] = -gain * grad_all[mask]
    return v

def wall_push(dx_vec, x_vec, box_width, mask):
    mask = np.asarray(mask, dtype=bool)
    mL = mask & (x_vec < wall_range)
    if np.any(mL):
        depth = (wall_range - x_vec[mL]) / wall_range
        kick = wall_k * (depth**2)
        dx_vec[mL] += np.minimum(kick, 0.015)
    mR = mask & (x_vec > (box_width - wall_range))
    if np.any(mR):
        depth = (wall_range - (box_width - x_vec[mR])) / wall_range
        kick = wall_k * (depth**2)
        dx_vec[mR] -= np.minimum(kick, 0.015)

def update_positions():
    global x, y, n_particles, brownian_strength, drift_strength, D_a, D_c
    # Brownian + drift
    dx = np.random.normal(0, brownian_strength, n_particles)
    dy = np.random.normal(0, brownian_strength, n_particles)
    if field_on[0]:
        dx += species * drift_strength
    # Mean-field diffusion
    dx += density_push(x, (species == -1), box_width, nbins, smooth_kernel, D_a)
    dx += density_push(x, (species == 1),  box_width, nbins, smooth_kernel, D_c)
    # Integrate
    x += dx; y += dy
    y = np.mod(y, box_height)
    apply_repulsion(x, y, n_particles, particle_radius, repulsion_strength)
    # Anions reflect
    left_a = (species == -1) & (x < particle_radius)
    right_a = (species == -1) & (x > (box_width - particle_radius))
    if np.any(left_a):  x[left_a] = 2 * particle_radius - x[left_a]
    if np.any(right_a): x[right_a] = 2 * (box_width - particle_radius) - x[right_a]
    # Cations wrap
    left_c = (species == 1) & (x < particle_radius)
    right_c = (species == 1) & (x > (box_width - particle_radius))
    if np.any(left_c):
        x[left_c] = box_width - (particle_radius + tiny_eps)
        y[left_c] = np.random.uniform(0, box_height, left_c.sum())
    if np.any(right_c):
        x[right_c] = particle_radius + tiny_eps
        y[right_c] = np.random.uniform(0, box_height, right_c.sum())
    return x, y

# ====================================================
# Helper functions
# ====================================================
def refresh_scatter():
    global scat
    c = np.where(species == 1, 'red', 'blue')
    scat.set_offsets(np.c_[x, y])
    scat.set_facecolors(c)
    size_pt = size_slider.val if 'size_slider' in globals() else 12.0
    scat.set_sizes(np.full(n_particles, float(size_pt)**2))

def toggle_field(event):
    field_on[0] = not field_on[0]
    if field_on[0]:
        button.label.set_text("Power OFF")
        ax_button.set_facecolor("lightgray")
        print("Power ON: Electric field applied")
    else:
        button.label.set_text("Power ON")
        ax_button.set_facecolor("white")
        print("Power OFF: Electric field removed")
    plt.draw()

def add_particles(k=50):
    global x, y, species, n_particles
    k = int(k)
    if k <= 0: return
    x_new = np.random.rand(k) * box_width
    y_new = np.random.rand(k) * box_height
    k_c = k // 2
    k_a = k - k_c
    sp_new = np.array([1]*k_c + [-1]*k_a)
    np.random.shuffle(sp_new)
    x = np.concatenate([x, x_new])
    y = np.concatenate([y, y_new])
    species = np.concatenate([species, sp_new])
    n_particles = species.size
    refresh_scatter()

def remove_particles(k=50):
    global x, y, species, n_particles
    if n_particles <= 10:  # keep at least 10
        return
    k = int(min(k, n_particles - 10))
    idx = np.arange(n_particles)
    drop = np.random.choice(idx, size=k, replace=False)
    keep = np.setdiff1d(idx, drop, assume_unique=False)
    x = x[keep]; y = y[keep]; species = species[keep]
    n_particles = species.size
    refresh_scatter()


# ====================================================
# Plot setup
# ====================================================
fig, ax = plt.subplots(figsize=(8, 6))
plt.subplots_adjust(left=0.08, right=0.98, bottom=0.38)

colors = np.where(species == 1, 'red', 'blue')
dot_size_pts = 12.0
scat = ax.scatter(x, y, c=colors, s=np.full(n_particles, dot_size_pts**2), zorder=3)

ax.set_xlim(0, box_width)
ax.set_ylim(0, box_height)
ax.set_title("Ion motion in polymer cell")
ax.axvline(0, color='gray', linewidth=3, zorder=0)
ax.axvline(box_width, color='gray', linewidth=3, zorder=0)
ax.get_yaxis().set_visible(False)

# ====================================================
# Widgets
# ====================================================
# Sliders row 1
ax_brown = plt.axes([0.10, 0.22, 0.35, 0.03])
ax_drift = plt.axes([0.55, 0.22, 0.35, 0.03])
ax_Da    = plt.axes([0.10, 0.17, 0.35, 0.03])
ax_Dc    = plt.axes([0.55, 0.17, 0.35, 0.03])
ax_size  = plt.axes([0.10, 0.12, 0.35, 0.03])
# Sliders row 2
ax_wallk   = plt.axes([0.10, 0.07, 0.35, 0.03])
ax_wallrng = plt.axes([0.55, 0.07, 0.35, 0.03])
# Buttons row
ax_button = plt.axes([0.10, 0.01, 0.15, 0.05])
ax_fps    = plt.axes([0.30, 0.01, 0.15, 0.05])
ax_add    = plt.axes([0.55, 0.01, 0.10, 0.05])
ax_rem    = plt.axes([0.70, 0.01, 0.10, 0.05])

# Sliders
brown_slider = Slider(ax_brown, 'Brownian', 0.0, 0.15, valinit=brownian_strength)
drift_slider = Slider(ax_drift, 'Drift',     0.0, 0.06, valinit=drift_strength)
Da_slider    = Slider(ax_Da,    'D_a',       0.0, 0.06, valinit=D_a)
Dc_slider    = Slider(ax_Dc,    'D_c',       0.0, 0.06, valinit=D_c)
size_slider  = Slider(ax_size,  'Size (pt)', 4.0, 36.0, valinit=dot_size_pts)
wallk_slider = Slider(ax_wallk, 'Wall k',    0.0, 0.10, valinit=wall_k)
wallrng_slider = Slider(ax_wallrng, 'Wall range', 0.0, 1.0, valinit=wall_range)

brown_slider.on_changed(lambda v: globals().__setitem__('brownian_strength', float(v)))
drift_slider.on_changed(lambda v: globals().__setitem__('drift_strength', float(v)))
Da_slider.on_changed(lambda v: globals().__setitem__('D_a', float(v)))
Dc_slider.on_changed(lambda v: globals().__setitem__('D_c', float(v)))
size_slider.on_changed(lambda v: scat.set_sizes(np.full(n_particles, float(v)**2)))
wallk_slider.on_changed(lambda v: globals().__setitem__('wall_k', float(v)))
wallrng_slider.on_changed(lambda v: globals().__setitem__('wall_range', float(v)))

# Buttons
button = Button(ax_button, 'Power ON', color='white', hovercolor='lightgray')
button.on_clicked(lambda e: toggle_field(e))
btn_add = Button(ax_add, '+50', color='white', hovercolor='lightgray')
btn_rem = Button(ax_rem, '−50', color='white', hovercolor='lightgray')
btn_add.on_clicked(lambda e: add_particles(50))
btn_rem.on_clicked(lambda e: remove_particles(50))

# FPS box
ax_fps.axis('off')
fps_text = ax_fps.text(0.5, 0.5, 'FPS: --', ha='center', va='center', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='white', edgecolor='0.7', alpha=0.9))
_last = [time.perf_counter()]
_fps_ema = [0.0]
_alpha_fps = 0.15

# ====================================================
# Concentration profiles
# ====================================================
profile_bins = np.linspace(0, box_width, profile_nbins + 1)
centers = 0.5 * (profile_bins[:-1] + profile_bins[1:])
y_lo, y_hi = 0.10 * box_height, 0.90 * box_height
y_span = y_hi - y_lo
profile_cmax = 10
alpha_profile = 0.15
spatial_kernel = np.array([1, 4, 6, 4, 1], dtype=float)
spatial_kernel /= spatial_kernel.sum()
prof_c_ema = np.zeros(profile_nbins)
prof_a_ema = np.zeros(profile_nbins)
line_c, = ax.plot(centers, np.full_like(centers, y_lo), color='red', alpha=0.8, lw=2.2, zorder=4)
line_a, = ax.plot(centers, np.full_like(centers, y_lo), color='blue', alpha=0.8, lw=2.2, zorder=4)

# ====================================================
# Animation
# ====================================================
def animate(frame):
    new_x, new_y = update_positions()
    counts_c, _ = np.histogram(new_x[species == 1],  bins=profile_bins)
    counts_a, _ = np.histogram(new_x[species == -1], bins=profile_bins)
    prof_c_ema[:] = (1 - alpha_profile) * prof_c_ema + alpha_profile * counts_c
    prof_a_ema[:] = (1 - alpha_profile) * prof_a_ema + alpha_profile * counts_a
    c_smooth = smooth1d_edge(prof_c_ema, spatial_kernel)
    a_smooth = smooth1d_edge(prof_a_ema, spatial_kernel)
    y_c = y_lo + (np.clip(c_smooth, 0, profile_cmax) / profile_cmax) * y_span
    y_a = y_lo + (np.clip(a_smooth, 0, profile_cmax) / profile_cmax) * y_span
    line_c.set_data(centers, y_c)
    line_a.set_data(centers, y_a)
    scat.set_offsets(np.c_[new_x, new_y])
    now = time.perf_counter()
    dt = now - _last[0]; _last[0] = now
    inst_fps = 1.0 / dt if dt > 0 else float('inf')
    _fps_ema[0] = inst_fps if _fps_ema[0] == 0 else (1 - _alpha_fps) * _fps_ema[0] + _alpha_fps * inst_fps
    fps_text.set_text(f'FPS: {_fps_ema[0]:.1f}')
    return scat, line_c, line_a, fps_text

if __name__ == "__main__":
    ani = FuncAnimation(fig, animate, interval=30, blit=False)
    plt.show()