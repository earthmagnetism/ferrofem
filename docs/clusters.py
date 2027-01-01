"""Write the data files of clusters.html (needs NumPy and Matplotlib).

python clusters.py INPUT_DIR

INPUT_DIR holds, for each assembly of N platelets, stateN.npz with coords (nodes, 3) in metres, m (states, nodes, 3) or its
surface part m_oct (states, surface nodes, 2) in octahedral form, field_mT, M, and the curves loop0 and loop1 (2, k) of field and M, and forcN.npz with Bc_mT, Bu_mT and rho. tets.npz holds the tetrahedra of one platelet.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NODES = 868
U = [0.6614378277661477, 0.0, 0.75]
ROW = {
    30: ["30", "26,040", "Tesla T4", "75", "1.2 GiB", "19 min"],
    100: ["100", "86,800", "A100", "1,989", "9.8 GiB", "2.6 h"],
    200: ["200", "173,600", "A100", "1,989", "22.1 GiB", "6.3 h"],
    400: ["400", "347,200", "A100", "1,989", "51.0 GiB", "16.1 h"],
}


def surface(tets):
    faces = {}
    for t in tets:
        for f, o in (((1, 2, 3), 0), ((0, 3, 2), 1), ((0, 1, 3), 2), ((0, 2, 1), 3)):
            tri = [int(t[i]) for i in f]
            faces.setdefault(tuple(sorted(tri)), []).append(tri)
    return np.array([v[0] for v in faces.values() if len(v) == 1])


def octahedral(m):
    m = m / np.abs(m).sum(-1, keepdims=True)
    x, y, z = np.moveaxis(m, -1, 0)
    s = lambda v: np.where(v >= 0, 1.0, -1.0)
    a = np.where(z < 0, (1 - np.abs(y)) * s(x), x)
    b = np.where(z < 0, (1 - np.abs(x)) * s(y), y)
    return np.rint(127 * np.stack([a, b], -1)).astype(np.int8)


def main(src):
    out = Path(__file__).resolve().parent / "clusters"
    out.mkdir(exist_ok=True)
    sizes = [n for n in ROW if (src / f"state{n}.npz").exists()]
    tri = surface(np.load(src / "tets.npz")["tets"])
    bnd = np.unique(tri)
    new = np.full(NODES, -1)
    new[bnd] = np.arange(len(bnd))
    tri = new[tri]

    meta = None
    clusters = {}
    for n in sizes:
        d = np.load(src / f"state{n}.npz")
        x = d["coords"].astype(float).reshape(n, NODES, 3)[:, bnd]
        if meta is None:
            p = x[0] - x[0].mean(0)
            axis = np.linalg.svd(p, full_matrices=False)[2][2]
            h = p @ axis
            top, bot = np.flatnonzero(h > h.max() * 0.999), np.flatnonzero(h < h.min() * 0.999)
            flat = p - np.outer(h, axis)
            under = bot[np.argmin(np.linalg.norm(flat[bot] - flat[top[0]], axis=1))]
            corner = top[np.argmax(np.linalg.norm(flat[top], axis=1))]
            inside = np.isin(tri, top).all(1)
            meta = dict(u=U, nv=len(bnd), tri=tri.ravel().tolist(), pair=[int(top[0]), int(under)], corner=int(corner),
                        face=top.tolist(), ftri=tri[inside].tolist())
        x = x.reshape(-1, 3)
        x -= 0.5 * (x.max(0) + x.min(0))
        x /= np.linalg.norm(x, axis=1).max()
        folder = out / f"cluster{n}"
        folder.mkdir(exist_ok=True)
        (folder / "geometry.bin").write_bytes(np.rint(x * 32767).astype("<i2").tobytes())
        keep = [k for k, b in enumerate(d["field_mT"]) if n == 30 or abs(b) <= 100 or round(float(b)) % 25 == 0]
        for i, k in enumerate(keep):
            if "m_oct" in d:
                m = d["m_oct"][k]
            else:
                m = octahedral(d["m"][k].reshape(n, NODES, 3)[:, bnd].reshape(-1, 3).astype(float))
            (folder / f"{i:03d}.bin").write_bytes(m.tobytes())

        f = np.load(src / f"forc{n}.npz")
        rho = f["rho"]
        v = np.nanmax(np.abs(rho))
        fig, ax = plt.subplots(figsize=(3.4, 3.5), layout="constrained")
        im = ax.pcolormesh(f["Bc_mT"], f["Bu_mT"], rho * 1e4, cmap="RdBu_r", vmin=-v * 1e4, vmax=v * 1e4, shading="gouraud", rasterized=True)
        ax.axhline(0, color="0.3", lw=0.5, ls=":")
        ax.set(xlim=(0, 120), ylim=(-110, 70), xlabel="$B_c$ (mT)", ylabel="$B_u$ (mT)")
        fig.colorbar(im, ax=ax, pad=0.02, label=r"$\rho$ ($10^{-4}$ mT$^{-2}$)")
        fig.savefig(out / f"forc{n}.png", dpi=180)
        plt.close(fig)

        dirs = "four field directions, averaged" if n == 30 else "one field direction"
        clusters[str(n)] = dict(
            n=n, dir=f"clusters/cluster{n}", forc=f"clusters/forc{n}.png", start=-20.0,
            forc_note=f"{n} platelets, {dirs}, smoothing factor 6.",
            states=[[round(float(b), 2), round(float(a), 4)] for b, a in zip(d["field_mT"][keep], d["M"][keep])],
            loop=[[[round(float(b), 1), round(float(a), 4)] for b, a in zip(bb, mm)] for bb, mm in (d["loop0"], d["loop1"])],
            loop_title="Hysteresis loop",
            row=ROW[n])
    note = ("The time includes the assembly of the field operators. "
            "All states were accepted on double-precision residuals. "
            "For 30 platelets, the row describes the 75 states down to −50 mT and back; the states from −55 to −250 mT were "
            "added on a CPU, the rising branch of the loop is the mirror image of the descending one, and the FORC diagram "
            "comes from a separate run on the same mesh.")
    (out / "clusters.json").write_text(json.dumps(dict(meta, note=note, clusters=clusters), separators=(",", ":")))
    for n in sizes:
        files = list((out / f"cluster{n}").iterdir())
        print(n, "platelets:", len(files) - 1, "states,", f"{sum(p.stat().st_size for p in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
