"""CLI: python -m bellman_archive.run (independent of python run.py)."""
import argparse
from .config import Config
from .runner import train


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name, field in Config.__dataclass_fields__.items():
        default = field.default
        result.add_argument("--" + name.replace("_", "-"), default=default,
                            type=type(default) if default is not None else str)
    return result


def main():
    p = parser()
    config = Config(**vars(p.parse_args()))
    try:
        config.validate()
    except ValueError as error:
        p.error(str(error))
    train(config)


if __name__ == "__main__":
    main()
