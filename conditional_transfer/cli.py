"""Main conditional-transfer command with same-generation context."""
from main_olco import Config, parser


_OPTIONS = set('''
problem n epistasis bot-k bot-modes instance instance-path instance-seed
objective policy-arch replay-variant latent-dim latent-conditioning cross-training fresh-latent
ratio-reference kl-reference surrogate-clipping utility-scale ppo-kl-coef ppo-clip
ppo-entropy-coef ppo-uniform-mix ppo-epochs hidden layers embedding-dim likelihood-chunk-size
budget batch-size lr reward grad-clip seed device log-every save-every out threads
replay-pool-size replay-capacity replay-topk replay-selection replay-temperature replay-coef fresh-ppo-coef
transfer-weight transfer-teacher-normalization transfer-grad-ratio transfer-delta transfer-samples transfer-loss transfer-eta
transfer-scale-mode transfer-scale-window transfer-scale-eps transfer-scale-fallback transfer-scale
'''.split())


def main():
    cli = parser(options=_OPTIONS, description=__doc__)
    cli.set_defaults(objective='continuous-posterior-ppo-replay',replay_variant='conditional-transfer')
    args = cli.parse_args()
    if (args.objective,args.replay_variant)!=('continuous-posterior-ppo-replay','conditional-transfer'):
        cli.error('run.py supports conditional-transfer; use python -m legacy.latent.run or python -m legacy.diffusion.run for legacy objectives')
    try:
        config = Config(**vars(args)).validate()
        from environment.continuous_runner import train_continuous
        train_continuous(config)
    except (ValueError,FileNotFoundError,FileExistsError) as error:
        cli.error(str(error))
