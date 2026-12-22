"""Generate the pipeline configuration files without configuring a C++ build."""

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=directory.parents[1] / "config")
    args = parser.parse_args()
    for generator in sorted(directory.glob("gen_*.py")):
        output = args.output_dir / (generator.stem.removeprefix("gen_") + ".json")
        print(f"Generating {output}", flush=True)
        subprocess.run([sys.executable, generator, output], check=True)


if __name__ == "__main__":
    main()
