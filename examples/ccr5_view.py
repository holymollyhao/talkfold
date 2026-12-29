"""Render the CCR5 input and a steered sample from the intracellular side."""

import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from biotite.structure.io import save_structure

from talkfold.evaluation import kabsch_align, load_atom_array


def _load(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Attribute 'auth_atom_id' not found.*", category=UserWarning)
        return load_atom_array(Path(path))


def _render(folder, color):
    # Run PyMOL in its own environment so its NumPy need not match Boltz's.
    script = f"""load pose.pdb, receptor
hide everything
dss
show cartoon
color 0xCFD5DC
color 0x{color}, resi 205-235
set cartoon_fancy_helices, 1
set cartoon_loop_radius, 0.34
set cartoon_smooth_loops, 1
set cartoon_flat_sheets, 1
set orthoscopic, 1
set ray_shadows, 0
set ambient_occlusion_mode, 1
set ambient, 0.39
set specular, 0.2
set antialias, 2
set max_threads, 4
bg_color white
set ray_opaque_background, 1
viewport 1000, 1000
set_view (1,0,0, 0,1,0, 0,0,1, 0,0,-150, 0,0,0, 90,210,-20)
png pose.png, 1000, 1000, ray=1
quit
"""
    (folder / "view.pml").write_text(script)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(["pymol", "-cq", "view.pml"], cwd=folder, env=env,
                   stdout=subprocess.DEVNULL, check=True)
    return plt.imread(folder / "pose.png")


def compare_ccr5(result, sample=None):
    """Align the receptor core and use a common orthographic camera."""
    before = _load(result.baseline_cif_path)
    idx = int(np.argmax(result.ranking_scores)) if sample is None else int(sample)
    after = _load(result.steered_cif_paths[idx])
    after_label = (
        "TalkFold"
        if sample is None
        else f"TalkFold (sample {idx + 1} of {len(result.steered_cif_paths)})"
    )
    ca = before.coord[before.atom_name == "CA"].astype(float)
    core = ((before.res_id < 200) | (before.res_id > 235)) & (before.atom_name == "CA")
    # GPCR positions 3.50 and 6.30 in the bundled CCR5 construct.
    markers = (before.atom_name == "CB") & np.isin(before.res_id, [105, 209])
    left, right = before.coord[markers]
    z = ca[206:210].mean(0) - ca[224:228].mean(0)
    z /= np.linalg.norm(z)
    y = np.cross(z, right - left)
    y /= np.linalg.norm(y)
    view = np.column_stack((np.cross(y, z), y, z))
    origin = ca.mean(0) + view[:, 0]
    ref = before.coord[core].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), dpi=150)
    for ax, atoms, label, color in [
        (axes[0], before, "Unsteered (Boltz-2)", "F08C3C"),
        (axes[1], after, after_label, "00B5FF"),
    ]:
        if not np.array_equal(atoms.res_id, before.res_id) or not np.array_equal(atoms.atom_name, before.atom_name):
            raise ValueError("CCR5 predictions have different atom orderings.")
        rotation, shift = kabsch_align(atoms.coord[core], ref)
        atoms.coord = (atoms.coord @ rotation.T + shift - origin) @ view
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_structure(folder / "pose.pdb", atoms)
            image = _render(folder, color)
        span = 150 * np.tan(np.deg2rad(10))
        ax.imshow(image, extent=(-span, span, -span, span))
        a, b = atoms.coord[markers]
        ax.plot(*np.stack((a, b)).T[:2], 'o--', color='#0B2C4A', lw=1.6,
                ms=5, markerfacecolor='white', markeredgewidth=1.4,
                path_effects=[effects.withStroke(linewidth=3, foreground='white')])
        ax.set_title(label, fontsize=17, color='#0B2C4A')
        ax.text(.5, .015, f"TM3–TM6   {np.linalg.norm(b-a):.1f} Å", transform=ax.transAxes,
                ha='center', color='#0B2C4A', fontsize=14)
        ax.axis('off')
    fig.subplots_adjust(left=0, right=1, top=.92, bottom=0, wspace=.03)
    plt.show()
