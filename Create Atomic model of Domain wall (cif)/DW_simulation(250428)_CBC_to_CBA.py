import os
import numpy as np
from ase.visualize import view
import ase.io as io
from ase.build import mx2


def create_moire_pattern(size, lattice_constant, interlayer_spacing,
                          vacuum=20.0, output_dir='.'):
    """
    Generate a bilayer moiré pattern, center it in a 3D cell with vacuum, and save as CIF.

    Returns the ASE Atoms object.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Build and shift layers
    bottom = mx2('WSe2', size=size, a=lattice_constant)
    middle = mx2('WSe2', size=size, a=lattice_constant)
    top = mx2('WSe2', size=size, a=lattice_constant)
    middle.translate([-
        -0.5 * lattice_constant,
        -np.sqrt(3) / 6 * lattice_constant,
        interlayer_spacing
    ])
    top.translate([0, 0,
        interlayer_spacing * 2
    ])
    bilayer = bottom + middle + top

    # Step 2: Embed in 3D cell and center in z
    a, b = bilayer.cell[0], bilayer.cell[1]
    c = np.array([0.0, 0.0, vacuum])
    bilayer.set_cell([a, b, c], scale_atoms=False)
    bilayer.center(axis=2, vacuum=vacuum)
    bilayer.pbc = [True, True, False]

    # Save raw bilayer
    raw_cif = os.path.join(output_dir, 'bilayer_raw.cif')
    io.write(raw_cif, bilayer)
    print(f"Saved raw bilayer to {raw_cif}")

    return bilayer


def apply_domain_wall(bilayer, lattice_constant, interlayer_spacing, size, DW_width):
    """
    Step 2: Slide atoms to form a domain wall, using the original Burgers-splitting scheme.
    """
    burgers = -np.array([-0.5, np.sqrt(3) / 6, 0.0]) * lattice_constant
    burgers_unit = burgers / DW_width
    err = 1e-3
    initial = size[0] * 0.7

    # Identify top-layer by half-cell height
    c_half = bilayer.cell[2][2] *2 / 3 # bottom layer만 C position으로 움직일 것이므로, c_half를 이렇게 설정함
    # 단 변수명 (top_idx)를 바꾸지는 않았음
    top_idx = [i for i, atom in enumerate(bilayer) if atom.position[2] < c_half]

    for idx in top_idx:
        pos = bilayer.positions[idx]
        proj = (np.sqrt(3) / 3) * pos[0] + pos[1]

        # full shift region
        if proj >= (initial + DW_width) * np.sqrt(3) * lattice_constant / 3 - err:
            bilayer.positions[idx] += burgers
        # within domain wall
        else:
            for j in range(DW_width):
                low = (initial + j) * np.sqrt(3) * lattice_constant / 3 - err
                high = (initial + j + 1) * np.sqrt(3) * lattice_constant / 3 - err
                if low <= proj < high:
                    bilayer.positions[idx] += burgers_unit * j
                    break
                
                
    cif_dw = os.path.join(output_dir, 'bilayer_domainwall.cif')
    io.write(cif_dw, bilayer)
    print(f"Saved domain-wall modified structure to '{cif_dw}'")
    
    return bilayer


def rotate_and_crop(bilayer, angle_deg, rect_start, rect_size, output_dir='.'):
    """
    Step 3 & 4: Rotate the cell around z, then crop atoms outside a rectangular window,
    and redefine the cell to the cropped rectangle.

    angle_deg: degrees clockwise
    rect_start: 어디서부터 crop할건지
    rect_size: (width_x, height_y) in Å, defines rectangle in rotated coordinates
    """
    os.makedirs(output_dir, exist_ok=True)
    theta = -np.deg2rad(angle_deg)  # clockwise rotation
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])

    # Rotate all atom positions
    xyz = bilayer.get_positions()
    xy_rot = xyz[:, :2].dot(R.T)
    xyz_rot = np.column_stack((xy_rot, xyz[:, 2]))
    bilayer.set_positions(xyz_rot)

    # Crop using rect_start and rect_size
    x0, y0 = rect_start
    width, height = rect_size
    keep = [i for i, pos in enumerate(xyz_rot)
            if x0 <= pos[0] <= x0 + width and y0 <= pos[1] <= y0 + height]
    cropped = bilayer[keep]

    # Shift cropped atoms so the crop window becomes the new origin
    positions = cropped.get_positions()
    positions[:, 0] -= x0
    positions[:, 1] -= y0
    cropped.set_positions(positions)

    # Redefine the cell as the rectangle dimensions
    c_vec = bilayer.cell[2]
    new_cell = np.array([
        [width,   0.0,   0.0],
        [0.0,  height,   0.0],
        [0.0,    0.0, c_vec[2]]
    ])
    cropped.set_cell(new_cell, scale_atoms=False)
    cropped.pbc = [False, False, False]

    # Save cropped CIF with updated cell
    out_cif = os.path.join(output_dir, 'bilayer_rect.cif')
    io.write(out_cif, cropped)
    print(f"Saved rotated + cropped CIF to {out_cif} (with new rectangular cell)")

    # Visualize single cell
    view(cropped, repeat=(1, 1, 1))
    return cropped


if __name__ == '__main__':
    size = (200, 200, 1)
    lattice_constant = 3.29
    interlayer_spacing = 6.485
    DW_width = 50
    vacuum = interlayer_spacing / 2
    output_dir = 'output_structures'
    crop_size = (80, 15, 1)

    # Define rectangle window (choose dims that suit your STEM sim)
    rect_start = (size[0]/3.2 * lattice_constant * 0.7, size[1]/3.2 * lattice_constant * 0.7) # 마지막에 곱한 숫자: 위치 조정용
    rect_size = (crop_size[0] * lattice_constant, crop_size[1] * lattice_constant)
    rotation_angle = 60  # degrees clockwise

    # Pipeline
    bil = create_moire_pattern(size, lattice_constant, interlayer_spacing,
                                vacuum, output_dir)
    bil = apply_domain_wall(bil, lattice_constant, interlayer_spacing, size, DW_width)
    rotate_and_crop(bil, rotation_angle, rect_start, rect_size, output_dir)
