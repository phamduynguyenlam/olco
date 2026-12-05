"""Main conditional-transfer command with same-generation context."""
from main_olco import Config, parser


def main():
    cli = parser()
    try:
        config = Config(**vars(cli.parse_args()))
        from environment.runner import train
        train(config)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        cli.error(str(error))
