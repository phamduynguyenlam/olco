"""python -m bellman_batch.run"""
from .config import Config, parser
from .trainer import train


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
