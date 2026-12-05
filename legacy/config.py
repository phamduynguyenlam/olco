"""Select the preserved latent and diffusion families from the historical schema."""
from main_olco import Config, parser


def run(family):
    cli = parser(description=f'OLCO legacy {family} runner')
    if family=='diffusion':
        cli.set_defaults(policy_arch='masked-diffusion',objective='diffusion-posterior-ppo')
    args = cli.parse_args()
    if args.replay_variant=='conditional-transfer':
        cli.error('Run conditional-transfer through python run.py')
    if (args.policy_arch=='masked-diffusion')!=(family=='diffusion'):
        cli.error(f'{family} entry point does not accept this policy architecture')
    try:
        config = Config(**vars(args)).validate()
        from environment.runner import train
        train(config)
    except (ValueError,FileNotFoundError,FileExistsError) as error:
        cli.error(str(error))
