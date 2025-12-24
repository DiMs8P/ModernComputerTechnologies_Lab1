from pathlib import Path
from typing import Dict, List, Iterator, Tuple

Index3 = Tuple[int, int, int]

def load_area_file(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        toks = [t for t in f.read().split() if t]
    x_min, x_max = map(int, toks[0:2])
    y_min, y_max = map(int, toks[2:4])
    z_min, z_max = map(int, toks[4:6])
    x_cells, y_cells, z_cells = map(int, toks[6:9])
    inclusions_count = int(toks[9])

    inclusions = []
    idx = 10
    for _ in range(inclusions_count):
        x_range = (float(toks[idx]), float(toks[idx + 1]))
        y_range = (float(toks[idx + 2]), float(toks[idx + 3]))
        z_range = (float(toks[idx + 4]), float(toks[idx + 5]))
        P = (float(toks[idx + 6]), float(toks[idx + 7]), float(toks[idx + 8]))
        idx += 9
        inclusions.append({"x": x_range, "y": y_range, "z": z_range, "P": P})

    return {
        "x_min": float(x_min), "x_max": float(x_max),
        "y_min": float(y_min), "y_max": float(y_max),
        "z_min": float(z_min), "z_max": float(z_max),
        "x_cells": x_cells, "y_cells": y_cells, "z_cells": z_cells,
        "inclusions": inclusions,
        "inclusions_count": inclusions_count,
    }


def cell_size(cfg: Dict):
    dx = (cfg["x_max"] - cfg["x_min"]) / cfg["x_cells"]
    dy = (cfg["y_max"] - cfg["y_min"]) / cfg["y_cells"]
    dz = (cfg["z_max"] - cfg["z_min"]) / cfg["z_cells"]
    return dx, dy, dz


def cell_bounds_xyz(i: int, j: int, k: int, cfg: Dict):
    dx, dy, dz = cell_size(cfg)
    x0 = cfg["x_min"] + i * dx
    y0 = cfg["y_min"] + j * dy
    z0 = cfg["z_min"] + k * dz
    return {"x": (x0, x0 + dx), "y": (y0, y0 + dy), "z": (z0, z0 + dz)}


def idx_to_ijk(n: int, Nx: int, Ny: int) -> Index3:
    k = n // (Nx * Ny)
    r = n % (Nx * Ny)
    j = r // Nx
    i = r % Nx
    return i, j, k


def is_single_cell(obj):
    return isinstance(obj, tuple) and len(obj) == 3 and all(isinstance(v, int) for v in obj)


def compute_ranges_from_cells(cfg: Dict, cells: List[Index3]):
    xs = []
    ys = []
    zs = []
    for (i, j, k) in cells:
        b = cell_bounds_xyz(i, j, k, cfg)
        xs += list(b["x"])
        ys += list(b["y"])
        zs += list(b["z"])
    return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))


def format_range(r):
    return f"{r[0]:.1f} {r[1]:.1f}"


def write_area_file(path: Path, cfg: Dict, placement: List):
    n_incl = cfg["inclusions_count"]
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(f"{cfg['x_min']:.0f} {cfg['x_max']:.0f}\n")
        f.write(f"{cfg['y_min']:.0f} {cfg['y_max']:.0f}\n")
        f.write(f"{cfg['z_min']:.0f} {cfg['z_max']:.0f}\n")
        f.write(f"{cfg['x_cells']} {cfg['y_cells']} {cfg['z_cells']}\n\n")
        f.write(f"{n_incl}\n\n")

        if len(placement) == n_incl:
            for idx in range(n_incl):
                pos = placement[idx]
                cells = [pos] if is_single_cell(pos) else list(pos)
                xr, yr, zr = compute_ranges_from_cells(cfg, cells)
                P = cfg["inclusions"][idx]["P"]
                f.write(format_range(xr) + "\n")
                f.write(format_range(yr) + "\n")
                f.write(format_range(zr) + "\n")
                f.write(f"{int(P[0])} {int(P[1])} {int(P[2])}\n\n")
            return

        if all(is_single_cell(x) for x in placement):
            first_cells = list(placement)
        else:
            first = placement[0]
            if is_single_cell(first):
                first_cells = [first]
            else:
                first_cells = list(first)

        xr, yr, zr = compute_ranges_from_cells(cfg, first_cells)
        P0 = cfg["inclusions"][0]["P"]
        f.write(format_range(xr) + "\n")
        f.write(format_range(yr) + "\n")
        f.write(format_range(zr) + "\n")
        f.write(f"{int(P0[0])} {int(P0[1])} {int(P0[2])}\n\n")

        for idx in range(1, n_incl):
            incl = cfg["inclusions"][idx]
            f.write(format_range(incl["x"]) + "\n")
            f.write(format_range(incl["y"]) + "\n")
            f.write(format_range(incl["z"]) + "\n")
            P = incl["P"]
            f.write(f"{int(P[0])} {int(P[1])} {int(P[2])}\n\n")


def write_area_files_from_generator(
    cfg: Dict,
    placements: Iterator,
    out_dir: str = "./data/output/areas",
    filename_template: str = "area_{:05d}.txt",
    start_index: int = 1,
    max_files: int = None,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written = 0
    Nx, Ny, Nz = cfg["x_cells"], cfg["y_cells"], cfg["z_cells"]

    for n, placement in enumerate(placements, start=start_index):
        if max_files is not None and written >= max_files:
            break
        
        if isinstance(placement, int):
            placement_norm = [idx_to_ijk(placement, Nx, Ny)]
        elif is_single_cell(placement):
            placement_norm = [placement]
        else:
            placement_norm = list(placement)

        path = out_path / filename_template.format(n)
        write_area_file(path, cfg, placement_norm)

        written += 1

    return written


def generate_single_cell(cfg: Dict) -> Iterator[Index3]:
    Nx, Ny, Nz = cfg["x_cells"], cfg["y_cells"], cfg["z_cells"]
    for k in range(Nz):
        for j in range(Ny):
            for i in range(Nx):
                yield (i, j, k)


def generate_rectangles_dx_dz(cfg: Dict,
                              min_dx: int = 1,
                              min_dz: int = 1,
                              max_dx: int = None,
                              max_dz: int = None) -> Iterator[List[Index3]]:
    Nx, Ny, Nz = cfg["x_cells"], cfg["y_cells"], cfg["z_cells"]
    if max_dx is None:
        max_dx = Nx
    if max_dz is None:
        max_dz = Nz

    min_dx = max(1, min_dx)
    min_dz = max(1, min_dz)
    max_dx = min(Nx, max_dx)
    max_dz = min(Nz, max_dz)

    for dx in range(min_dx, max_dx + 1):
        for dz in range(min_dz, max_dz + 1):
            if dx == 1 and dz == 1:
                continue
            for k0 in range(0, Nz - dz + 1):
                for j0 in range(0, Ny):
                    for i0 in range(0, Nx - dx + 1):
                        block = [
                            (i, j, k)
                            for i in range(i0, i0 + dx)
                            for j in range(j0, j0 + 1)
                            for k in range(k0, k0 + dz)
                        ]
                        yield block


if __name__ == "__main__":
    cfg = load_area_file("./data/input/area.txt")

    written_single = write_area_files_from_generator(
        cfg,
        generate_single_cell(cfg),
        out_dir="./dataset/areas",
        filename_template="area_{:04d}.txt",
        start_index=1
    )
    print("Сгенерировано одиночных файлов:", written_single)

    start_idx = written_single + 1
    written_rect = write_area_files_from_generator(
        cfg,
        generate_rectangles_dx_dz(cfg, min_dx=1, min_dz=1, max_dx=None, max_dz=None),
        out_dir="./dataset/areas",
        filename_template="area_{:04d}.txt",
        start_index=start_idx
    )
    print("Сгенерировано прямоугольников:", written_rect)
    print("Всего файлов:", written_single + written_rect)
