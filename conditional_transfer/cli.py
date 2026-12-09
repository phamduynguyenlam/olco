"""OLCO entry point."""
import sys

from main_olco import Config, parser


def main():
    cli = parser()
    cli.add_argument('--resume',help='Resume a schema-2 checkpoint into a new output directory')
    try:
        options = vars(cli.parse_args())
        resume_path = options.pop('resume')
        from environment.runner import train
        if resume_path is None:
            train(Config(**options))
            return
        from utils.checkpoints import load_checkpoint
        from utils.logging_utils import resolve_device
        supplied = {arg.split('=',1)[0] for arg in sys.argv[1:] if arg.startswith('--')}
        runtime_flags = ('out','device','threads','log_every','save_every','debug')
        allowed = {'--resume','--no-debug',*('--'+name.replace('_','-') for name in runtime_flags)}
        if supplied-allowed:
            raise ValueError('--resume takes training settings from the checkpoint')
        _,payload = load_checkpoint(resume_path,resolve_device(options['device']))
        config = payload['resolved_config']
        config.out = options['out']
        config.device = options['device']
        for name in runtime_flags[2:]:
            if '--'+name.replace('_','-') in supplied or name=='debug' and '--no-debug' in supplied:
                setattr(config,name,options[name])
        train(config,payload)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        cli.error(str(error))
