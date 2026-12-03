"""Install vanilla RL-EDA preference replay after the IO and pairing adapters."""
import ast
from pathlib import Path


MARKER = '# OLCO preference replay v1'


def replace_once(source,anchor,replacement):
    if source.count(anchor)!=1:
        raise ValueError(f'Unknown RL-EDA replay adapter anchor: {anchor!r}')
    return source.replace(anchor,replacement,1)


def patch_replay(source_dir):
    main = source_dir/'main_rl_eda.py'
    strategy = source_dir/'eda_strategies/RL_EDA.py'
    main_text = main.read_text(encoding='utf-8-sig')
    strategy_text = strategy.read_text(encoding='utf-8-sig')
    if '# OLCO benchmark defaults' not in main_text:
        main_text = replace_once(main_text,"    parser.add_argument('type_problem', type=str,",
            "    # OLCO benchmark defaults\n    parser.add_argument('type_problem', type=str, nargs='?', default='QUBO',")
        main_text = replace_once(main_text,"    parser.add_argument('dim', type=int,",
            "    parser.add_argument('dim', type=int, nargs='?', default=128,")
        main_text = replace_once(main_text,"    parser.add_argument('type_instance', type=int,",
            "    parser.add_argument('type_instance', type=int, nargs='?', default=5,")
        for option in ('nb_instances_test','nb_restarts'):
            anchor = f"    parser.add_argument('--{option}', type=int, default=10,"
            main_text = replace_once(main_text,anchor,anchor.replace('default=10','default=1'))
    if MARKER not in main_text:
        main_text = replace_once(main_text,'    args = parser.parse_args()',f'''    {MARKER}
    from utils.rl_eda_replay import RLReplay, add_replay_options, validate_replay_options
    add_replay_options(parser)
    args = parser.parse_args()
    validate_replay_options(parser, args)''')
        anchor = '    strategy.soft_coupling_chunk_size = args.soft_coupling_chunk_size'
        main_text = replace_once(main_text,anchor,anchor+'''
    strategy.grad_clip = args.grad_clip
    if args.replay_coef>0:
        strategy.preference_replay = RLReplay(args)''')
    if MARKER not in strategy_text:
        anchor = '        self.nb_instances = nb_instances'
        strategy_text = replace_once(strategy_text,anchor,anchor+f'''
        {MARKER}
        preference = getattr(self, 'preference_replay', None)
        if preference is not None:
            preference.reset(nb_instances)''')
        anchor = '        # OLCO population pairing v1'
        strategy_text = replace_once(strategy_text,anchor,'''        preference = getattr(self, 'preference_replay', None)
        if preference is not None:
            preference.select(self, input_pop, sorted)
        clip = getattr(self, 'grad_clip', 0.)
        # OLCO population pairing v1''')
        anchor = '                sade_optimizer.step()\n                continue'
        strategy_text = replace_once(strategy_text,anchor,'''                if clip:
                    torch.nn.utils.clip_grad_norm_(self.generator.parameters(), clip)
                sade_optimizer.step()
                continue''')
        anchor = '            global_loss.backward()\n\n            sade_optimizer.step()'
        strategy_text = replace_once(strategy_text,anchor,'''            if preference is not None:
                if epoch==self.nb_train-1:
                    preference.metrics['fresh_policy_loss'] = global_loss.detach().item()
                if preference.behavior is not None:
                    pref_loss, margin = preference.loss(self, dag, generated_probas)
                    weighted = preference.args.replay_coef*pref_loss
                    global_loss = global_loss+weighted
                    if epoch==self.nb_train-1:
                        preference.metrics.update(replay_preference_margin_after=margin.item(),
                            replay_preference_loss_after=pref_loss.detach().item(),
                            replay_loss_weighted=weighted.detach().item())

            global_loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), clip)
            sade_optimizer.step()''')
        anchor = "        self.last_update_metrics = {'policy_loss': global_loss.detach().item(), 'kl': d_kl.detach().item()}"
        strategy_text = replace_once(strategy_text,anchor,anchor+'''
        if preference is not None:
            preference.finish(self, input_pop, sorted)''')
    for path,source in ((main,main_text),(strategy,strategy_text)):
        ast.parse(source)
        if source!=path.read_text(encoding='utf-8-sig'):
            path.write_text(source,encoding='utf-8',newline='\n')
    scripts = Path(__file__).resolve().parent
    (source_dir/'utils/rl_eda_replay.py').write_bytes((scripts/'rl_eda_replay.py').read_bytes())
    for name in ('loss.py','elite_replay.py','benchmark_protocol.py'):
        (source_dir/'utils'/name).write_bytes((scripts.parent/'utils'/name).read_bytes())
