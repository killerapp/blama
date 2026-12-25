#!/usr/bin/env python3
"""Lets NVIDIA's own assembler look at the programs blama writes for CUDA. Developers only: blama never needs it.

  pip install nvidia-cuda-nvcc
  BLAMA_PTX=/tmp/ptx blood test -k "text"     writes them to /tmp/ptx, which must exist
  python3 tools/ptx.py /tmp/ptx [sm_89]       sm_89 is the RTX 4090 and the default

It lists the registers each program takes on that card (at most 255) and what spills into slow memory.
It fails if the assembler refuses one. That a program is accepted doesn't mean its answers are right.
"""
import pathlib, re, shutil, subprocess, sys, sysconfig, tempfile


def assembler():
    for place in {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}:
        for found in pathlib.Path(place).glob("nvidia/cu*/bin/ptxas*"):
            return str(found)
    return shutil.which("ptxas") or sys.exit("no ptxas: pip install nvidia-cuda-nvcc")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tool, card = assembler(), sys.argv[2] if len(sys.argv) > 2 else "sm_89"
    files = sorted(pathlib.Path(sys.argv[1]).glob("*.ptx"))
    if not files:
        sys.exit(f"no .ptx files in {sys.argv[1]}")
    bad = 0
    with tempfile.TemporaryDirectory() as folder:
        for file in files:
            done = subprocess.run([tool, "-v", "--gpu-name", card, str(file), "-o", f"{folder}/out"], capture_output=True, text=True)
            said = done.stdout + done.stderr
            if done.returncode:
                bad += 1
                print(f"{file.stem}: REFUSED\n{said.strip()}")
                continue
            used = re.search(r"Used (\d+) registers", said)
            spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", said)
            lost = sum(map(int, spills.groups())) if spills else 0
            print(f"{file.stem}: {used.group(1) if used else '?'} registers, {f'SPILLS {lost} bytes' if lost else 'no spills'}")
    sys.exit(1 if bad else 0)


main()
