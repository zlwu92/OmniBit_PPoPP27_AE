import argparse
import os
import sys
import subprocess
import shlex
import tempfile
from colorama import Fore, Style
from .command_tool import exe_command


cuurent_dir = os.path.dirname(os.path.abspath(__file__))
small_input = os.path.join(cuurent_dir, "../datasets_small/input/abcde.txt")

root_path = os.environ.get('BITGEN_ROOT')
def pcre2pablo(pcre, pablo):

    icgrep_cmd = [
        f"{root_path}/parabix-devel/build/icgrep",
        # '-e="' + pcre + '"',
        "-e=" + pcre,
        f"-print-pablo={pablo}",
        "-c",
        "-if-insertion-gap=2147483647",
        "-disable-matchstar",
        "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        small_input,
    ]
    exe_command(icgrep_cmd, check=False, shell=False)
    return pablo


def pcrefile2pablo(pcre_file_path, pablo):
    icgrep_cmd = [
        f"{root_path}/parabix-devel/build/icgrep",
        # '-e="' + pcre + '"',
        "-f=" + pcre_file_path,
        f"-print-pablo={pablo}",
        "-c",
        "-if-insertion-gap=2147483647",
        "-disable-matchstar",
        "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        small_input,
    ]
    # print(f"Running icgrep command: {' '.join(icgrep_cmd)}")
    output = exe_command(icgrep_cmd, check=False, shell=False)
    # print(f"{Fore.YELLOW}{output=}{Style.RESET_ALL}")
    # print(f"small_input: {small_input}")
    return output


def run_icgrep(pcre, text, repeat=1, input_size=-1, verbose=True):
    icgrep_cmd = [
        f"{root_path}/parabix-devel/build/icgrep",
        "-e=" + pcre,
        "-c",
        # "-if-insertion-gap=2147483647",
        # "-disable-matchstar",
        # "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        f"-d={repeat}",
        f"-s={input_size}",
        text,
    ]
    output = exe_command(icgrep_cmd, check=False, shell=False, verbose=verbose)
    return output


def run_icgrep_from_file(file_path, text, repeat=1, input_size=-1, verbose=True):
    configured_pablo_output = os.environ.get("BITGEN_ICGREP_PABLO_OUTPUT")
    pablo_output = configured_pablo_output or os.path.join(
        tempfile.gettempdir(), f"bitgen_icgrep_{os.getpid()}.pablo"
    )
    icgrep_cmd = [
        f"{root_path}/parabix-devel/build/icgrep",
        "-f=" + file_path,
        "-c",
        f"-print-pablo={pablo_output}",
        "-if-insertion-gap=2147483647",
        "-disable-Unicode-linebreak",
        # "-disable-log2-bounded-repetition",
        # "-disable-Unicode-matchstar",
        f"-d={repeat}",
        f"-s={input_size}",
        text,
    ]
    try:
        output = exe_command(icgrep_cmd, check=False, shell=False, verbose=verbose)
        print(f"{Fore.YELLOW}{icgrep_cmd=}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{output=}{Style.RESET_ALL}")
        return output
    finally:
        if configured_pablo_output is None and os.path.exists(pablo_output):
            os.unlink(pablo_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PCRE to Pablo")
    args = parser.parse_args()
