# utils/io_utils.py
import torch
from pathlib import Path
import numpy as np
from utils.logger import default_logger

class BasisReader:
    """Read basis0..basis7 files from a directory. Supports text (hex per-line) and binary (uint32) modes."""

    def __init__(self, base_dir="/wzl/bitstream/BitGen/", num_basis=8, binary=False, logger=None):
        self.base_dir = Path(base_dir)
        self.num_basis = num_basis
        self.binary = binary
        self.logger = logger or default_logger

    def read_all_basis(self, n=None):
        """Return list of torch tensors (cpu tensors)."""
        tensors = []
        for i in range(self.num_basis):
            vals = self._read_one(i, n)
            arr = np.array(vals, dtype=np.uint32)
            t = torch.from_numpy(arr.copy()).to(dtype=torch.uint32)
            tensors.append(t)
        self.logger.info(f"Read {len(tensors)} basis tensors from {self.base_dir} (mode={'binary' if self.binary else 'text'})")
        return tensors

    def _read_one(self, idx, n=None):
        fname = self.base_dir / f"basic_stream_31250_{idx}.in"
        if not fname.exists():
            raise FileNotFoundError(f"Basis file not found: {fname}")
        if self.binary:
            arr = np.fromfile(str(fname), dtype=np.uint32, count=n)
            return arr.tolist()
        vals = []
        with open(fname, "r") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    v = int(s, 16)
                except ValueError:
                    raise ValueError(f"Bad hex token in {fname}: {s!r}")
                vals.append(v)
                if n is not None and len(vals) >= n:
                    break
        return vals

# precompute bitcount table
BITCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    
def get_output_nonzero_bits(gpu_results: np.ndarray) -> np.int64:
    """Get the number of non-zero bits in each output integer."""
    # results: shape (num_elements, )
    # view as bytes
    as_bytes = gpu_results.view(np.uint8)
    # lookup bitcount for each byte, then sum
    total_bits = np.sum(BITCOUNT_TABLE[as_bytes])
    
    return total_bits



def read_basis_from_dir(basis_dir: str, fmt: str, n: int):
    """
    Read files named:
      basic_stream_31250_0.in ... basic_stream_31250_7.in

    fmt: 'text' or 'binary'
      - text: each line is an octal representation (base-8) of a uint32
      - binary: raw little-endian uint32 binary array
    Returns list of torch tensors (cpu)
    """
    tensors = []
    p = Path(basis_dir)
    for i in range(8):
        # fname = p / f'basic_stream_{n}_{i}.in'
        fname = p / f'basic_stream_3125000_{i}.in'
        # fname = p / f'basic_stream_{n}_{7-i}.in'
        # fname = p / f'bitstream_segment_{i}.in'
        if not fname.exists():
            raise FileNotFoundError(f"Basis file not found: {fname}")
        if fmt == 'binary':
            arr = np.fromfile(str(fname), dtype=np.uint32)
            if arr.size < n:
                raise ValueError(f"File {fname} contains {arr.size} < requested n={n}")
            arr = arr[:n]
            t = torch.from_numpy(arr.copy()).to(dtype=torch.uint32)
        else:
            vals = []
            with open(fname, 'r') as f:
                for ln in f:
                    s = ln.strip()
                    # print(s)
                    if not s:
                        continue
                    # vals.append(int(s, 16))  # octal parse
                    original_int = int(s, 16)
                    binary_stream = format(original_int, f'032b')
                    reversed_int = int(binary_stream[::-1], 2)
                    vals.append(reversed_int)
                    if len(vals) >= n:
                        break
            if len(vals) < n:
                raise ValueError(f"File {fname} contains only {len(vals)} < requested n={n}")
            arr = np.array(vals[:n], dtype=np.uint32)
            t = torch.from_numpy(arr.copy()).to(dtype=torch.uint32)
        tensors.append(t)
    return tensors

# precompute bitcount table
BITCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)