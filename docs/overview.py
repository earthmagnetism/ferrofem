"""Draw overview.svg, the figure of the documentation page (needs PyTorch and Matplotlib; a few minutes on a CPU).

    python docs/overview.py
"""
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import LinearNDInterpolator
import ferrofem as ff
from ferrofem.forc import CheckedSweep, bracketed_grid, forc_distribution

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.7})

# (a) vortex state, central plane
mesh = ff.make_sphere_mesh(100e-9, n_sub=3, n_rad=4)
model = ff.FerroFEM(mesh, ff.magnetite(20.0))
x, y, z = mesh.coords.T
r = np.hypot(x, y) + 1e-12
core = np.exp(-(r / 20e-9)**2)
m, *_ = model.relax(ff.normalize(np.column_stack([-y / r * (1 - core), x / r * (1 - core), core + 1e-3])), tol=1e-4)
at = LinearNDInterpolator(mesh.coords * 1e9, m)
fine, coarse = np.linspace(-50, 50, 201), np.linspace(-44, 44, 12)
F, C = np.meshgrid(fine, fine), np.meshgrid(coarse, coarse)
mz = at(np.stack([F[0], F[1], 0 * F[0]], -1))[..., 2]
arrows = at(np.stack([C[0], C[1], 0 * C[0]], -1))

# (b) descending branch, four field directions in one batch
dirs = np.array([[0, 0, 1], [1, 1, 0], [1, 1, 1], [1, 2, 3]], float)
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
start = dirs[None] + 0.05 * np.random.default_rng(0).normal(size=(mesh.n_nodes, 4, 3))
start /= np.linalg.norm(start, axis=-1, keepdims=True)
state = [torch.as_tensor(start[..., i].copy()) for i in range(3)]
solver = ff.PureGPUBatchedSolver(model, device="cpu", precision="fp64")
fields = np.arange(200., -201., -10.)
branch = []
with tempfile.TemporaryDirectory() as logs:
    sweep = CheckedSweep(solver, solver, logs)
    for b in fields:
        *state, _ = sweep(*state, torch.as_tensor(1e-3 * b * dirs.T.copy()), context=f"{b:+.0f} mT",
                          tol=1e-4, maxit=4000, tol_mode="rms")
        along = sum(s.numpy() * dirs[:, i] for i, s in enumerate(state))
        branch.append(mesh.node_vols @ along / mesh.total_volume)
branch = np.array(branch)

# (c) FORC diagram of the 30 interacting platelets supplied with the source
run = ROOT / "benchmarks/mumag/forc_v3_colab/FORC_v3/9c331f44a581/coupled/checked_68e57889c1486126d7db"
data = np.load(run / "forc_cluster30_t4_o4.npz")
B = data["B_grid_mT"]
rho = forc_distribution(B, bracketed_grid(data["B_irreg_mT"], data["M_grid_irreg"], B), sf=6)
Br, Ba = np.meshgrid(B, B, indexing="ij")
Bc, Bu = (Ba - Br) / 2, (Ba + Br) / 2
rho = np.where(Bc >= 12, rho, np.nan) / np.nanmax(rho)          # full fit window only

fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15, 1.2]})
im = ax[0].pcolormesh(fine, fine, mz, cmap="viridis", vmin=0, vmax=1, rasterized=True)
ax[0].quiver(*C, arrows[..., 0], arrows[..., 1], color="white", scale=15, width=0.009)
ax[0].set(aspect="equal", xlabel="x (nm)", ylabel="y (nm)", xticks=[-50, 0, 50], yticks=[-50, 0, 50], xlim=(-53, 53), ylim=(-53, 53))
fig.colorbar(im, ax=ax[0], location="top", shrink=0.85, label="$m_z$", ticks=[0, 0.5, 1])
for k, (name, style, colour) in enumerate(zip(["[001]", "[110]", "[111]", "[123]"], ["-", "--", "-.", ":"],
                                              ["#0b5f98", "#c2571a", "#2a7f62", "#7a4a9e"])):
    ax[1].plot(fields, branch[:, k], style, color=colour, lw=1.6, label=name)
ax[1].set(xlabel="Field (mT)", ylabel="Magnetisation $M/M_s$", xlim=(-208, 208), ylim=(-1.08, 1.08))
ax[1].legend(frameon=False, loc="lower right", title="Field along", title_fontsize=7)
im = ax[2].pcolormesh(Bc, Bu, rho, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
ax[2].axhline(0, color="0.4", lw=0.6)
ax[2].set(xlabel="Coercivity $B_c$ (mT)", ylabel="Interaction field $B_u$ (mT)", xlim=(12, 100), ylim=(-75, 75), xticks=[20, 40, 60, 80, 100])
fig.colorbar(im, ax=ax[2], location="top", shrink=0.85, label="FORC density / maximum", ticks=[-1, 0, 1])
for a, letter in zip(ax, "abc"):
    a.spines[["top", "right"]].set_visible(False)
    a.set_title(letter, loc="left", fontweight="bold", fontsize=9)
fig.savefig(ROOT / "docs/overview.svg", dpi=200)
fig.savefig(Path(tempfile.gettempdir()) / "ferrofem_overview.png", dpi=200)
np.savetxt(Path(tempfile.gettempdir()) / "ferrofem_branch.csv", np.column_stack([fields, branch]), delimiter=",", fmt="%.4f")
print("Bc range with data", np.nanmin(Bc[np.isfinite(rho)]), np.nanmax(Bc[np.isfinite(rho)]))
