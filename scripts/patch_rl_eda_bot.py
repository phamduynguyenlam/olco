"""Install the BoT entry points in the vendored RL-EDA runner."""
import ast
from pathlib import Path


def patch_bot(source_dir):
    root = Path(__file__).resolve().parents[1]
    template = root / 'baseline/RL-EDA/source_code/environment/bot.py'
    adapter = source_dir / 'environment/bot.py'
    if adapter.resolve() != template:
        source = template.read_text(encoding='utf-8')
        source = source.replace('str(Path(__file__).resolve().parents[4])', repr(str(root)), 1)
        adapter.write_text(source, encoding='utf-8', newline='\n')
    path = source_dir / 'main_rl_eda.py'
    source = path.read_text(encoding='utf-8-sig')
    marker = '# OLCO Best-of-Traps v1'
    if marker in source:
        return
    changes = [
        ("help='type_problem : QUBO, NK or NK3'", "help='type_problem : QUBO, NK, NK3 or BOT'"),
        ("    args = parser.parse_args()", f"""    {marker}
    from environment.bot import add_bot_options, load_bot_instances, run_bot
    add_bot_options(parser)
    args = parser.parse_args()
    bot_instances = load_bot_instances(parser, args) if args.type_problem == 'BOT' else None"""),
        ("    # OLCO: portable output paths", """    bot_metadata = {}
    if bot_instances is not None:
        type_instance = args.bot_k
        metadata = [benchmark.instance_metadata for benchmark in bot_instances]
        hashes = [item['sha256'] for item in metadata]
        bot_metadata = dict(n=dim, instance_source='file', raw_optimum=dim,
                            instance_metadata=metadata,
                            instance_sha256=hashes[0] if len(hashes) == 1 else hashes)

    # OLCO: portable output paths"""),
        ('    # OLCO soft run naming v1', """    if bot_instances is not None:
        instances = str(args.instance) if nb_instances_test == 1 else f'{args.instance}to{args.instance + nb_instances_test - 1}'
        problem_tag = problem_label('bot', N, None, 'file', instances, seed,
                                    bot_k=args.bot_k, bot_modes=args.bot_modes)
    # OLCO soft run naming v1"""),
        ('json.dump(vars(args), config_file, indent=2)', 'json.dump({**vars(args), **bot_metadata}, config_file, indent=2)'),
        ('{**vars(args), "started_at": started_at.isoformat()', '{**vars(args), **bot_metadata, "started_at": started_at.isoformat()'),
        ('    if (type_problem == "QUBO"):\n        list_scores', """    if bot_instances is not None:
        run_bot(strategy, bot_instances, nb_restarts, budget, run_logger, pathResult + name_file_result)
    elif (type_problem == "QUBO"):
        list_scores"""),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f'Unrecognized RL-EDA BoT integration point: {old}')
        source = source.replace(old, new, 1)
    ast.parse(source)
    path.write_text(source, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    patch_bot(Path(__file__).resolve().parents[1] / 'baseline/RL-EDA/source_code')
