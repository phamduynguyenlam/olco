"""Reapply the tracked RL-EDA population-pairing prototype after the IO adapter."""
import ast
from pathlib import Path


MARKER = '# OLCO population pairing v1'


def pairing_edits(main, strategy):
    if MARKER not in main:
        anchor = '    args = parser.parse_args()'
        flags = '''    # OLCO population pairing v1
    parser.add_argument('--train-pairing', choices=['independent', 'random-bank', 'sinkhorn'], default='independent')
    parser.add_argument('--ot-eps', type=float, default=0.1, help='Sinkhorn temperature for mean NLL cost')
    parser.add_argument('--ot-max-iters', type=int, default=200)
'''
        validation = '''
    import math
    if not math.isfinite(args.ot_eps) or args.ot_eps <= 0 or args.ot_max_iters < 1:
        parser.error('--ot-eps must be finite and positive; --ot-max-iters must be positive')
    if args.train_pairing != 'independent':
        if (args.type_problem not in ('QUBO', 'NK') or args.type_strategy != 'RL_EDA' or args.isUnivariate != 0
            or args.knownIG or args.fixSamplingOrder or args.fixUpdateOrder or args.learnOrder
            or args.dropoutGen != 0 or args.dropoutTrain != 0 or args.coeff_dropout != 1
            or args.withoutCausalMaskTraining or args.modeCritic or args.shareParameters
            or args.mode_gibbs_sampling):
            parser.error('Bank pairing prototype requires vanilla (sigma,sigma) RL-EDA on binary QUBO/NK')
'''
        if main.count(anchor) != 1:
            raise ValueError('Unrecognized upstream parser')
        main = main.replace(anchor, flags+anchor+validation)
        start = main.index('    strategy = factory.createStrategyEA(')
        end = main.index('\n', start)
        main = main[:end]+'''
    from utils.ot_pairing import PopulationPairing
    strategy.population_pairing = PopulationPairing(args.train_pairing, args.seed, args.ot_eps, args.ot_max_iters)
'''+main[end:]
    if MARKER not in strategy:
        start = strategy.index('    def updateDistribution(')
        index = strategy.index('        for epoch in pbar:', strategy.index('        proba_action_init =', start))
        strategy = strategy[:index]+'''        # OLCO population pairing v1
        pairing = getattr(self, 'population_pairing', None)
        matched_masks, pairing_metrics = (pairing.match(self, input_pop) if pairing is not None else (None, {}))
        self.last_pairing_metrics = pairing_metrics

'''+strategy[index:]
        anchor = '            if(self.sameDagTraining):'
        if strategy.count(anchor) != 1:
            raise ValueError('Unrecognized upstream training mask block')
        strategy = strategy.replace(anchor, '''            if matched_masks is not None:
                dag = matched_masks
            elif(self.sameDagTraining):''')
    # Upgrade the existing population-bank patch without duplicating CLI/hooks.
    if '--pairing-refresh' not in main:
        main = main.replace("    args = parser.parse_args()", "    parser.add_argument('--pairing-refresh', choices=['population', 'epoch'], default='population')\n    args = parser.parse_args()")
        main = main.replace('PopulationPairing(args.train_pairing, args.seed, args.ot_eps, args.ot_max_iters)',
                            'PopulationPairing(args.train_pairing, args.seed, args.ot_eps, args.ot_max_iters, args.pairing_refresh)')
    if '# OLCO epoch pairing v2' not in strategy:
        anchor = "        matched_masks, pairing_metrics = (pairing.match(self, input_pop) if pairing is not None else (None, {}))"
        if strategy.count(anchor) != 1:
            raise ValueError('Unrecognized population pairing block')
        strategy = strategy.replace(anchor, '''        # OLCO epoch pairing v2
        if pairing is not None:
            pairing.begin_population(self)
        matched_masks, pairing_metrics = (pairing.match(self, input_pop)
            if pairing is not None and pairing.refresh == 'population' else (None, {}))''')
        anchor = '            if matched_masks is not None:'
        strategy = strategy.replace(anchor, '''            if pairing is not None and pairing.mode != 'independent' and pairing.refresh == 'epoch':
                matched_masks, pairing_metrics = pairing.match(self, input_pop, epoch=epoch,
                                                               cost_generator=pairing.cost_generator)
                self.last_pairing_metrics = pairing_metrics
            if matched_masks is not None:''')
        anchor = '        # OLCO structured logging v1'
        if strategy.count(anchor) != 1:
            raise ValueError('Expected IO adapter before pairing patch')
        strategy = strategy.replace(anchor, '''        if pairing is not None and pairing.mode != 'independent' and pairing.refresh == 'epoch':
            self.last_pairing_metrics = pairing.finish_epochs()

'''+anchor)
    # Upgrade existing installations, preserving the NK3 exclusion (binary cost).
    main = main.replace("args.type_problem != 'QUBO'", "args.type_problem not in ('QUBO', 'NK')")
    main = main.replace('RL-EDA on QUBO', 'RL-EDA on binary QUBO/NK')
    # Cost-based hard matching and held assignments refreshed every k epochs.
    if '--pairing-cost' not in main:
        main = main.replace("['independent', 'random-bank', 'sinkhorn']", "['independent', 'random-bank', 'sinkhorn', 'hungarian']")
        main = main.replace('    args = parser.parse_args()', '''    parser.add_argument('--pairing-cost', choices=['nll', 'alignment', 'conditional-kl'], default='nll')
    parser.add_argument('--pairing-every', type=int, default=1)
    args = parser.parse_args()
    if args.pairing_every < 1 or (args.pairing_every != 1 and args.pairing_refresh != 'epoch'):
        parser.error('--pairing-every must be positive; values >1 require --pairing-refresh epoch')
    if args.pairing_cost == 'alignment' and args.train_pairing != 'independent' and args.typeModel != 'NeuralNet':
        parser.error('Alignment cost requires vanilla NeuralNet output layer')''')
        main = main.replace('args.ot_max_iters, args.pairing_refresh)',
                            'args.ot_max_iters, args.pairing_refresh, args.pairing_cost, args.pairing_every)')
    if '# OLCO pairing cost v3' not in strategy:
        strategy = strategy.replace('            pairing.begin_population(self)', '''            # OLCO pairing cost v3
            pairing.begin_population(self, input_pop, sorted, sorted_mask_gen, init_distributions, proba_action_init)''')
        strategy = strategy.replace("pairing.refresh == 'epoch':\n                matched_masks", "pairing.refresh == 'epoch' and epoch % pairing.refresh_every == 0:\n                matched_masks")
    if '--tail-window' not in main:
        main = main.replace("['nll', 'alignment', 'conditional-kl']", "['nll', 'alignment', 'conditional-kl', 'upper-tail-alignment']")
        main = main.replace('    args = parser.parse_args()', '''    parser.add_argument('--tail-window', type=int, default=10)
    parser.add_argument('--tail-quantile', type=float, default=0.8)
    parser.add_argument('--tail-temp-floor', type=float, default=1.0)
    args = parser.parse_args()
    import math
    if args.tail_window < 1 or not 0 < args.tail_quantile < 1 or not math.isfinite(args.tail_temp_floor) or args.tail_temp_floor <= 0:
        parser.error('Invalid upper-tail window, quantile or positive temperature floor')''')
        main = main.replace("args.pairing_cost == 'alignment'", "args.pairing_cost in ('alignment', 'upper-tail-alignment')")
        main = main.replace('args.pairing_cost, args.pairing_every)',
                            'args.pairing_cost, args.pairing_every, args.tail_window, args.tail_quantile, args.tail_temp_floor)')
    # Upgrade both fresh and previously patched checkouts.
    main = main.replace("['nll', 'alignment', 'conditional-kl', 'upper-tail-alignment']",
                        "['nll', 'alignment', 'conditional-kl', 'upper-tail-alignment', 'ei-alignment']")
    main = main.replace("args.pairing_cost in ('alignment', 'upper-tail-alignment')",
                        "args.pairing_cost in ('alignment', 'upper-tail-alignment', 'ei-alignment')")
    main = main.replace("['nll', 'alignment', 'conditional-kl', 'upper-tail-alignment', 'ei-alignment']",
                        "['nll', 'alignment', 'conditional-kl', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment']")
    main = main.replace("args.pairing_cost in ('alignment', 'upper-tail-alignment', 'ei-alignment')",
                        "args.pairing_cost in ('alignment', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment')")
    if '# OLCO entropy LP v1' not in main:
        main = main.replace("['independent', 'random-bank', 'sinkhorn', 'hungarian']",
                            "['independent', 'random-bank', 'sinkhorn', 'hungarian', 'entropy-lp']")
        main = main.replace("'best-of-two-alignment']", "'best-of-two-alignment', 'entropy-fitness']")
        main = main.replace("'best-of-two-alignment')", "'best-of-two-alignment', 'entropy-fitness')")
        main = main.replace('    args = parser.parse_args()', '''    args = parser.parse_args()
    # OLCO entropy LP v1
    if args.train_pairing == 'entropy-lp':
        if args.pairing_cost not in ('nll', 'entropy-fitness'):
            parser.error('entropy-lp requires --pairing-cost entropy-fitness (or default)')
        args.pairing_cost = 'entropy-fitness'
    elif args.pairing_cost == 'entropy-fitness':
        parser.error('--pairing-cost entropy-fitness requires --train-pairing entropy-lp')''')
    main = main.replace('Sinkhorn temperature for mean NLL cost',
                        'Sinkhorn temperature for sign-flipped NLL (mean log probability)')
    if '--pairing-bank-filter' not in main:
        main = main.replace('    args = parser.parse_args()', '''    parser.add_argument('--pairing-bank-filter', choices=['none', 'low-pop-likelihood'], default='none')
    parser.add_argument('--pairing-candidates', type=int, default=None, help='Number of candidate orders (default: lambda_)')
    args = parser.parse_args()
    # OLCO bank filter v1
    candidate_count = args.lambda_ if args.pairing_candidates is None else args.pairing_candidates
    if candidate_count < args.lambda_ or (args.pairing_bank_filter != 'none' and candidate_count <= args.lambda_):
        parser.error('--pairing-candidates must be >= lambda_; filtering requires strictly more candidates')
    if args.train_pairing == 'independent' and (args.pairing_bank_filter != 'none' or args.pairing_candidates is not None):
        parser.error('Bank filtering/candidates require a bank pairing mode')''')
        main = main.replace('args.tail_window, args.tail_quantile, args.tail_temp_floor)',
                            'args.tail_window, args.tail_quantile, args.tail_temp_floor, args.pairing_bank_filter, args.pairing_candidates)')
    # Soft context-weighted surrogate: keep all pre-existing hard paths intact.
    main = main.replace("'hungarian', 'entropy-lp']", "'hungarian', 'entropy-lp', 'sinkhorn-soft']")
    if '--soft-coupling-chunk-size' not in main:
        main = main.replace('    args = parser.parse_args()', '''    parser.add_argument('--soft-coupling-chunk-size', type=int, default=1)
    args = parser.parse_args()
    if args.soft_coupling_chunk_size < 1:
        parser.error('--soft-coupling-chunk-size must be positive')''')
        main = main.replace('    from utils.ot_pairing import PopulationPairing',
                            "    strategy.soft_coupling_chunk_size = args.soft_coupling_chunk_size\n    from utils.ot_pairing import PopulationPairing")
    if '# OLCO soft run naming v1' not in main:
        # Upgrade the initial soft prototype as well as pre-soft installations.
        old='''(f"rl-eda-sinkhorn-soft-{args.pairing_cost}-eps{args.ot_eps:g}-it{args.ot_max_iters}-c{args.soft_coupling_chunk_size}" if args.train_pairing == 'sinkhorn-soft' else "rl-eda")'''
        main=main.replace(old,'"rl-eda"')
        main=main.replace('    result_stem = experiment_name("rl-eda", problem_tag',
            '''    # OLCO soft run naming v1
    from utils.run_naming import rl_eda_algorithm
    result_stem = experiment_name(rl_eda_algorithm(args), problem_tag''')
    if '# OLCO soft coupling v1' not in strategy:
        anchor='            if matched_masks is not None:'
        strategy = strategy.replace(anchor, '''            # OLCO soft coupling v1
            if pairing is not None and pairing.mode == 'sinkhorn-soft':
                from utils.ot_pairing import soft_loss
                global_loss, d_kl, _ = soft_loss(self, input_pop, proba_action_init,
                    init_distributions, self.weights, matched_masks,
                    getattr(self, 'soft_coupling_chunk_size', 1), backward=True)
                sade_optimizer.step()
                continue
            if matched_masks is not None:''')
        # Include all real pair evaluations in soft-only logging.
        anchor="        # OLCO structured logging v1"
        strategy=strategy.replace(anchor,'''        if pairing is not None and pairing.mode == 'sinkhorn-soft':
            self.last_pairing_metrics['pairing_live_pairs'] = input_pop.shape[0]*input_pop.shape[1]**2*self.nb_train
            self.last_pairing_metrics['soft_coupling_chunk_size'] = getattr(self, 'soft_coupling_chunk_size', 1)

'''+anchor)
    if '# OLCO soft final loss v1' not in strategy:
        anchor="        if pairing is not None and pairing.mode == 'sinkhorn-soft':\n            self.last_pairing_metrics"
        strategy=strategy.replace(anchor,'''        # OLCO soft final loss v1
        if pairing is not None and pairing.mode == 'sinkhorn-soft':
            with torch.no_grad():
                global_loss, d_kl, _ = soft_loss(self, input_pop, proba_action_init,
                    init_distributions, self.weights, matched_masks,
                    getattr(self, 'soft_coupling_chunk_size', 1), backward=False)

        if pairing is not None and pairing.mode == 'sinkhorn-soft':
            self.last_pairing_metrics''')
    # Preserve run/population axes when either dimension is one.
    strategy=strategy.replace('self.generator(new_pop, DAG_input.squeeze(),',
                              'self.generator(new_pop, DAG_input.squeeze(-1),')
    ast.parse(main)
    ast.parse(strategy)
    return main, strategy


def patch_pairing(source_dir):
    source_dir = Path(source_dir)
    main, strategy = source_dir/'main_rl_eda.py', source_dir/'eda_strategies/RL_EDA.py'
    updated_main, updated_strategy = pairing_edits(main.read_text(encoding='utf-8-sig'), strategy.read_text(encoding='utf-8-sig'))
    main.write_text(updated_main, encoding='utf-8', newline='\n')
    strategy.write_text(updated_strategy, encoding='utf-8', newline='\n')
    layers=source_dir/'utils/rl_eda_utils.py'
    if layers.exists():
        text=layers.read_text(encoding='utf-8-sig')
        text=text.replace('output = output  + selected_bias.squeeze()',
                          'output = output  + selected_bias.squeeze(-1)')
        text=text.replace('output = output  + selected_bias.squeeze(2).squeeze(-1)',
                          'output = output  + selected_bias.squeeze(-1)')
        layers.write_text(text,encoding='utf-8',newline='\n')
    (source_dir/'utils/ot_pairing.py').write_bytes(Path(__file__).with_name('rl_eda_pairing.py').read_bytes())
    (source_dir/'utils/cost.py').write_bytes(Path(__file__).with_name('rl_eda_cost.py').read_bytes())
    (source_dir/'utils/soft_coupling.py').write_bytes((Path(__file__).resolve().parents[1]/'utils/soft_coupling.py').read_bytes())
    print(f'PAIRING_PATCHED directory={source_dir}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path(__file__).resolve().parents[1]/'baseline/RL-EDA/source_code')
    patch_pairing(parser.parse_args().source_dir)
