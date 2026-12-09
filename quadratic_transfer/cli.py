"""Command line for `python -m quadratic_transfer`."""
import sys

from .config import QACTConfig, parser

RUNTIME_FLAGS = ('out','device','threads','log_every','save_every','debug')


def main(argv=None):
    cli = parser()
    cli.add_argument('--resume',help='Resume a QACT checkpoint into a new output directory')
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        options = vars(cli.parse_args(argv))
        resume_path = options.pop('resume')
        from .runner import train
        if resume_path is None:
            return train(QACTConfig(**options))
        from .checkpoints import load_checkpoint
        from utils.logging_utils import resolve_device
        supplied = {arg.split('=',1)[0] for arg in argv if arg.startswith('--')}
        allowed = {'--resume','--no-debug',*('--'+name.replace('_','-') for name in RUNTIME_FLAGS)}
        if supplied-allowed:
            raise ValueError('--resume takes training settings from the checkpoint')
        _,payload = load_checkpoint(resume_path,resolve_device(options['device']))
        config = payload['resolved_config']
        config.out,config.device = options['out'],options['device']
        for name in RUNTIME_FLAGS[2:]:
            if '--'+name.replace('_','-') in supplied or name=='debug' and '--no-debug' in supplied:
                setattr(config,name,options[name])
        return train(config,payload)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        cli.error(str(error))
