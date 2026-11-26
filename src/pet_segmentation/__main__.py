import argparse
from importlib import import_module
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    handlers = ("train", "evaluate", "predict", "audit")
    if argv and argv[0] in handlers:
        import_module(f".{argv[0]}", __package__).main(argv[1:])
        return
    command = argparse.ArgumentParser(prog="pet-segmentation", description="Oxford-IIIT Pet segmentation experiments.")
    command.add_argument("command", choices=("train", "evaluate", "predict", "audit"))
    command.parse_args(argv)


if __name__ == "__main__":
    main()
