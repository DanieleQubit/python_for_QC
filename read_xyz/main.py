from pathlib import Path
import numpy as np


def read_xyz(path):
    """Read a single-frame XYZ file.

    Returns
    -------
    symbols : list[str]
    coords : np.ndarray, shape (n_atoms, 3), in the file's units (usually Å)
    """
    lines = Path(path).read_text().splitlines()

    try:
        n_atoms = int(lines[0])
    except (IndexError, ValueError):
        raise ValueError(f"{path}: first line must be the number of atoms")

    atom_lines = [line for line in lines[2:] if line.strip()]
    if len(atom_lines) != n_atoms:
        raise ValueError(
            f"{path}: header says {n_atoms} atoms, found {len(atom_lines)}"
        )

    symbols = []
    coords = np.empty((n_atoms, 3))
    for i, line in enumerate(atom_lines):
        parts = line.split()
        symbols.append(parts[0])
        coords[i] = [float(x) for x in parts[1:4]]

    return symbols, coords



if __name__ == "__main__":

    #symbols, coords = read_xyz("water.xyz")
    symbols, coords = read_xyz("bad.xyz")
    print(symbols)
    print(coords)
    print(coords.shape)
