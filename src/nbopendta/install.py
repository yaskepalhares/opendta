"""Register the kernel using the Python environment running this module."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from jupyter_client.kernelspec import KernelSpecManager


def install_kernel_spec(prefix=None):
    spec = {
        "argv": [sys.executable, "-m", "nbopendta", "-f", "{connection_file}"],
        "display_name": "OpenDTA (nbopendta)",
        "language": "stata",
    }
    with TemporaryDirectory() as directory:
        Path(directory, "kernel.json").write_text(json.dumps(spec), encoding="utf8")
        return KernelSpecManager().install_kernel_spec(
            directory, "nbopendta", user=prefix is None, prefix=prefix
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--user", action="store_true", help="Install for this user (default)")
    group.add_argument("--sys-prefix", action="store_const", const=sys.prefix, dest="prefix")
    group.add_argument("--prefix")
    print(install_kernel_spec(parser.parse_args().prefix))


if __name__ == "__main__":
    main()
