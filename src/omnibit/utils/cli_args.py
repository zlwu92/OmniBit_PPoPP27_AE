import argparse


def parse_cli():
    p = argparse.ArgumentParser(description='gParBit runner')
    p.add_argument('--ir', default='/wzl/BitGen/.tmp/code_0.pablo', help='Path to Pablo IR file')
    p.add_argument('--backend', choices=['pycuda', 'cudabindings', 'cupy', 'pybind'], default='cupy')
    p.add_argument('--n', type=int, default=31250, help='# words in the bitstreams')
    p.add_argument('--basis_dir', default='/wzl/BitGen/', help='Directory containing basis files')
    p.add_argument('--input_format', choices=['text','binary'], default='text', help='basis input format: text (octal per-line) or binary (raw uint32)')
    return p.parse_args()
