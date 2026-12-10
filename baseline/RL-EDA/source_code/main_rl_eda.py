import os
# Anaconda base ships Intel OpenMP twice (torch/lib and Library/bin).
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

from utils.run_naming import experiment_name, problem_label, run_start_time
from utils.olco_logging import BaselineLogger
import json
import numpy as np
import argparse
import datetime
import torch
import os
from pathlib import Path

# OLCO shared problems
PROBLEMS_DIR = Path(__file__).resolve().parents[3] / "problems"
import random
from random import sample
from eda_strategies.FactoryStrategyEA import FactoryStrategyEA
from eda_strategies.PBIL import PBIL
from eda_strategies.UMDA import UMDA
from time import time
from utils.walsh_expansion import WalshExpansion
from tqdm import tqdm
from environment.qubo import getTensorInstances_QUBO, get_Score_trajectoriesQUBO_cuda
from environment.nk import getTensorInstances_NK, get_Score_trajectoriesNK_cuda



import warnings
warnings.filterwarnings("ignore")


# Replication code for the article "Black-Box Combinatorial Optimization with Order-Invariant Reinforcement Learning"


if __name__ == '__main__':


    parser = argparse.ArgumentParser(description='Black-Box Combinatorial Optimization with Order-Invariant Reinforcement Learning')

    #General arguments
    # OLCO benchmark defaults
    parser.add_argument('type_problem', type=str, nargs='?', default='QUBO', help='type_problem : QUBO, NK, NK3 or BOT')
    parser.add_argument('dim', type=int, nargs='?', default=128, help='Instance size')
    parser.add_argument('type_instance', type=int, nargs='?', default=5,  help='Type instance. Corresponding to K for NK landscape, or to the type of PUBOi distribution for QUBO instances')
    
    # General options
    parser.add_argument('--type_strategy', type=str, default="RL_EDA", help='type_strategy : RL-EDA, UMDA, PBIL, ')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--device', type=str, default="cuda:0", help='device')
    parser.add_argument('--nb_instances_test', type=int, default=1, help="Number of different instances for the test")
    parser.add_argument('--nb_restarts', type=int, default=1, help="Nb restarts")
    parser.add_argument('--budget', type=int, default=10000, help='number of calls to the objective function')
    
    # Multivariate EDA variants
    parser.add_argument('--lambda_', type=int, default=10, help='lambda : size pop EDA')
    parser.add_argument('--typeModel', type=str, default="NeuralNet", help='typeModel')
    parser.add_argument('--isUnivariate', type=int, default=0, help='isUnivariate')
    parser.add_argument('--numberHiddenLayersG', type=int, default=1, help='numberHiddenLayersG')
    parser.add_argument('--nh', type=int, default=20, help='nh')
    
    #RL options
    parser.add_argument('--beta', type=float, default=1, help='beta : KL coefficient')
    parser.add_argument('--alpha', type=float, default=1, help='alpha : avantage coefficient')
    parser.add_argument('--nb_train', type=int, default=50, help='nb_train')

    # RL variants
    parser.add_argument('--knownIG', action='store_true')
    parser.add_argument('--fixSamplingOrder', action='store_true')
    parser.add_argument('--fixUpdateOrder', action='store_true')
    parser.add_argument('--learnOrder', action='store_true')
    parser.add_argument('--dropoutGen', type=float, default=0.0, help='additive structural dropout during generation')
    parser.add_argument('--dropoutTrain', type=float, default=0.0, help='additive structural dropout during learning')

    parser.add_argument('--coeff_dropout', type=float, default=1, help='additive structural dropout during learning')


    parser.add_argument('--withoutCausalMaskTraining', action='store_true')
    parser.add_argument('--modeCritic', action='store_true')

    parser.add_argument('--shareParameters', action='store_true')
    parser.add_argument('--history-context', action='store_true')
    parser.add_argument('--history-window', type=int, default=16)
    parser.add_argument('--history-hidden', type=int, default=32)
    parser.add_argument('--history-dim', type=int, default=16)

    parser.add_argument('--mode_gibbs_sampling', action='store_true')
    parser.add_argument('--nb_sampling_gibbs', type=int, default=10, help='nb_train')

    parser.add_argument('--log-every', type=int, default=1, help='Terminal interval in generations; CSV records every generation')
    # OLCO population pairing v1
    parser.add_argument('--train-pairing', choices=['independent', 'random-bank', 'sinkhorn', 'hungarian', 'entropy-lp', 'sinkhorn-soft'], default='independent')
    parser.add_argument('--ot-eps', type=float, default=0.1, help='Sinkhorn temperature for sign-flipped NLL (mean log probability)')
    parser.add_argument('--ot-max-iters', type=int, default=200)
    parser.add_argument('--pairing-refresh', choices=['population', 'epoch'], default='population')
    parser.add_argument('--pairing-cost', choices=['nll', 'alignment', 'conditional-kl', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment', 'entropy-fitness'], default='nll')
    parser.add_argument('--pairing-every', type=int, default=1)
    parser.add_argument('--tail-window', type=int, default=10)
    parser.add_argument('--tail-quantile', type=float, default=0.8)
    parser.add_argument('--tail-temp-floor', type=float, default=1.0)
    parser.add_argument('--pairing-bank-filter', choices=['none', 'low-pop-likelihood'], default='none')
    parser.add_argument('--pairing-candidates', type=int, default=None, help='Number of candidate orders (default: lambda_)')
    parser.add_argument('--soft-coupling-chunk-size', type=int, default=1)
    # OLCO preference replay v1
    from utils.rl_eda_replay import RLReplay, add_replay_options, validate_replay_options
    add_replay_options(parser)
    # OLCO Best-of-Traps v1
    from environment.bot import add_bot_options, load_bot_instances, run_bot
    add_bot_options(parser)
    args = parser.parse_args()
    if args.history_context and (
            args.type_strategy!='RL_EDA' or args.typeModel!='NeuralNet' or args.isUnivariate
            or args.shareParameters or args.modeCritic or args.learnOrder or args.mode_gibbs_sampling
            or args.train_pairing!='independent' or args.replay_coef
            or min(args.history_window,args.history_hidden,args.history_dim,args.nb_train)<1):
        parser.error('History context requires the independent neural RL-EDA baseline without replay or critic')
    bot_instances = load_bot_instances(parser, args) if args.type_problem == 'BOT' else None
    nasbench = None
    if args.type_problem == 'nasbench101':
        from benchmarks.nasbench101 import DEFAULT_INDEX, NASBench101
        from environment.nasbench import run_indexed_nasbench
        if args.dim!=26 or args.knownIG or args.nb_instances_test!=1:
            parser.error('nasbench101 requires dimension 26, one dataset instance and no knownIG')
        if args.nb_restarts<1 or args.lambda_<1 or args.budget<1 or args.budget%args.lambda_:
            parser.error('nasbench101 requires positive restarts and a positive budget divisible by lambda_')
        try:
            nasbench = NASBench101(args.instance_path or DEFAULT_INDEX,seed=args.seed)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    validate_replay_options(parser, args)
    if args.soft_coupling_chunk_size < 1:
        parser.error('--soft-coupling-chunk-size must be positive')
    # OLCO bank filter v1
    candidate_count = args.lambda_ if args.pairing_candidates is None else args.pairing_candidates
    if candidate_count < args.lambda_ or (args.pairing_bank_filter != 'none' and candidate_count <= args.lambda_):
        parser.error('--pairing-candidates must be >= lambda_; filtering requires strictly more candidates')
    if args.train_pairing == 'independent' and (args.pairing_bank_filter != 'none' or args.pairing_candidates is not None):
        parser.error('Bank filtering/candidates require a bank pairing mode')
    # OLCO entropy LP v1
    if args.train_pairing == 'entropy-lp':
        if args.pairing_cost not in ('nll', 'entropy-fitness'):
            parser.error('entropy-lp requires --pairing-cost entropy-fitness (or default)')
        args.pairing_cost = 'entropy-fitness'
    elif args.pairing_cost == 'entropy-fitness':
        parser.error('--pairing-cost entropy-fitness requires --train-pairing entropy-lp')
    import math
    if args.tail_window < 1 or not 0 < args.tail_quantile < 1 or not math.isfinite(args.tail_temp_floor) or args.tail_temp_floor <= 0:
        parser.error('Invalid upper-tail window, quantile or positive temperature floor')
    if args.pairing_every < 1 or (args.pairing_every != 1 and args.pairing_refresh != 'epoch'):
        parser.error('--pairing-every must be positive; values >1 require --pairing-refresh epoch')
    if args.pairing_cost in ('alignment', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment', 'entropy-fitness') and args.train_pairing != 'independent' and args.typeModel != 'NeuralNet':
        parser.error('Alignment cost requires vanilla NeuralNet output layer')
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

    if args.log_every < 1:
        parser.error('--log-every must be positive')

    device = args.device
    type_strategy = args.type_strategy
    dim = args.dim
    type_instance = args.type_instance
    type_problem = args.type_problem
    nb_restarts = args.nb_restarts
    nb_instances_test = args.nb_instances_test
    seed = args.seed
    lambda_ = args.lambda_
    verbose = args.verbose
    budget = args.budget
    typeModel = args.typeModel
    isUnivariate = args.isUnivariate
    knownIG = args.knownIG
    fixSamplingOrder = args.fixSamplingOrder
    fixUpdateOrder = args.fixUpdateOrder
    numberHiddenLayersG = args.numberHiddenLayersG
    nh = args.nh
    beta = args.beta
    dropoutGen = args.dropoutGen
    dropoutTrain = args.dropoutTrain
    withoutCausalMaskTraining = args.withoutCausalMaskTraining

    coeff_dropout = args.coeff_dropout

    nb_train = args.nb_train
    
    learnOrder = args.learnOrder

    modeCritic = args.modeCritic

    alpha = args.alpha

    shareParameters = args.shareParameters

    mode_gibbs_sampling = args.mode_gibbs_sampling
    nb_sampling_gibbs = args.nb_sampling_gibbs


    typeStrategy = "RL-EDA"




    
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    N = dim

    bot_metadata = {}
    if nasbench is not None:
        bot_metadata = {'instance_id':nasbench.instance_id, 'instance_metadata':nasbench.instance_metadata}
    if bot_instances is not None:
        type_instance = args.bot_k
        metadata = [benchmark.instance_metadata for benchmark in bot_instances]
        hashes = [item['sha256'] for item in metadata]
        bot_metadata = dict(n=dim, instance_source='file', raw_optimum=dim,
                            instance_metadata=metadata,
                            instance_sha256=hashes[0] if len(hashes) == 1 else hashes)

    # OLCO: portable output paths; algorithm and RNG behavior unchanged.
    pathResult = os.path.join("results", "results_Multivariate-RL-EDA", typeStrategy,
                              type_problem, str(dim), str(type_instance)) + os.sep
    os.makedirs(pathResult, exist_ok=True)
    # OLCO run naming v1
    started_at = run_start_time()
    first_instance = (args.instance or 1) if type_problem == "QUBO" else args.instance
    instance_range = f"{first_instance}to{first_instance + nb_instances_test - 1}"
    source = "catalog" if type_problem in ("NK", "NK3") else "rl-eda"
    if args.instance_path and type_problem in ("QUBO", "NK", "NK3"):
        source = "file"
    if type_problem in ("QUBO", "NK", "NK3"):
        bot_metadata.update(first_instance=first_instance, instance_source=source)
    problem_tag = problem_label(type_problem.lower(), N, type_instance, source, instance_range, seed)
    if bot_instances is not None:
        instances = str(args.instance) if nb_instances_test == 1 else f'{args.instance}to{args.instance + nb_instances_test - 1}'
        problem_tag = problem_label('bot', N, None, 'file', instances, seed,
                                    bot_k=args.bot_k, bot_modes=args.bot_modes)
    # OLCO soft run naming v1
    from utils.run_naming import rl_eda_algorithm
    result_stem = experiment_name(rl_eda_algorithm(args), problem_tag + f"-r{nb_restarts}", started_at)
    name_file_result = result_stem + ".txt"
    # Preserve every original CLI setting in a short sidecar instead of the filename.
    with open(os.path.join(pathResult, result_stem + ".config.json"), "x", encoding="utf-8") as config_file:
        json.dump({**vars(args), **bot_metadata}, config_file, indent=2)
    print("RESULT_FILE=" + os.path.abspath(pathResult + name_file_result), flush=True)

    if (type_problem == "QUBO"):

        instance_path = str(Path(args.instance_path) if args.instance_path else PROBLEMS_DIR / "QUBO") + os.sep
        tensor_Q_test = getTensorInstances_QUBO(instance_path, nb_instances_test, nb_restarts, N, type_instance, device,
                                                "test", first_instance=first_instance)
    elif(type_problem == "NK"):

        D = 2
        vectorIndex = np.zeros((type_instance + 1))
        for i in range(type_instance + 1):
            vectorIndex[i] = D ** (type_instance - i)
        vectorIndex_th = torch.tensor(vectorIndex, dtype=torch.float32).to(device)


        tensor_matrix_locus, tensor_matrix_contrib, tensor_Q_test = getTensorInstances_NK(str(Path(args.instance_path) if args.instance_path else PROBLEMS_DIR / "nk" / str(dim) / str(type_instance)) + os.sep, nb_instances_test, nb_restarts, lambda_, dim, D, type_instance, device, first_instance=first_instance)

    elif(type_problem == "NK3"):

        D = 3
        vectorIndex = np.zeros((type_instance + 1))
        for i in range(type_instance + 1):
            vectorIndex[i] = D ** (type_instance - i)
        vectorIndex_th = torch.tensor(vectorIndex, dtype=torch.float32).to(device)


        tensor_matrix_locus, tensor_matrix_contrib, tensor_Q_test = getTensorInstances_NK(str(Path(args.instance_path) if args.instance_path else PROBLEMS_DIR / "nk3" / str(dim) / str(type_instance)) + os.sep, nb_instances_test, nb_restarts, lambda_, dim, D, type_instance, device, first_instance=first_instance)

    elif (type_problem == "nasbench_full"):

        from bbdob import NasBench101
        from environment.nasbench import get_Score_trajectories_nasbench_cuda


        objective = NasBench101(filename=str(PROBLEMS_DIR / "NASBench101" / "nasbench_full.tfrecord"))
        N = 26
        
        

    factory = FactoryStrategyEA()


    if (type_problem == "NK3"):
        dim_variables = [3 for i in range(N)]
    elif nasbench is not None or type_problem in ("nasbench", "nasbench_full"):
        dim_variables = [2 for i in range(21)]
        dim_variables.extend([3 for i in range(5)])
        
    else:
        dim_variables = None


    strategy = factory.createStrategyEA(typeStrategy, dim, lambda_, alpha, beta, device,  typeModel, numberHiddenLayersG, nh, isUnivariate, dropoutGen, dropoutTrain, withoutCausalMaskTraining, dim_variables, learnOrder, 1, modeCritic, shareParameters, nb_train, coeff_dropout, mode_gibbs_sampling, nb_sampling_gibbs)
    strategy.soft_coupling_chunk_size = args.soft_coupling_chunk_size
    strategy.grad_clip = args.grad_clip
    if args.history_context:
        strategy.history_settings = (args.history_window,args.history_hidden,args.history_dim)
    if args.replay_coef>0:
        strategy.preference_replay = RLReplay(args)
    from utils.ot_pairing import PopulationPairing
    strategy.population_pairing = PopulationPairing(args.train_pairing, args.seed, args.ot_eps, args.ot_max_iters, args.pairing_refresh, args.pairing_cost, args.pairing_every, args.tail_window, args.tail_quantile, args.tail_temp_floor, args.pairing_bank_filter, args.pairing_candidates)

        
        
    # OLCO structured logging v1
    run_logger = BaselineLogger(pathResult + name_file_result, {**vars(args), **bot_metadata, "started_at": started_at.isoformat(), "time_zone": "Asia/Saigon"})
    strategy.run_logger = run_logger

    if(knownIG):
        
        if(type_problem == "QUBO" or type_problem == "NK" or type_problem == "NK3"):
            DAG = tensor_Q_test.unsqueeze(1).repeat(1, lambda_, 1, 1).to(device)
            DAG = torch.where(DAG != 0, 1, 0)
        else:
            print("IG unknown")
            
        strategy.setKnownDAG(DAG)
    
    if(fixSamplingOrder):
        
        order = torch.tensor(np.arange(dim)).to(device)
        
        order = order.unsqueeze(0).unsqueeze(1)
        order = order.repeat(nb_instances_test*nb_restarts, lambda_, 1)
        strategy.setKnownOrder(order)
    
    if(fixUpdateOrder):
        strategy.setSameDagTraining()

    

    if bot_instances is not None:
        run_bot(strategy, bot_instances, nb_restarts, budget, run_logger, pathResult + name_file_result)
    elif nasbench is not None:
        run_indexed_nasbench(strategy, nasbench, nb_restarts, budget, run_logger, pathResult + name_file_result)
    elif (type_problem == "QUBO"):
        list_scores = get_Score_trajectoriesQUBO_cuda(strategy, N, nb_instances_test, nb_restarts, budget, lambda_, tensor_Q_test, device, verbose, pathResult + name_file_result)
    
    elif (type_problem == "NK" or type_problem == "NK3"):
        list_scores = get_Score_trajectoriesNK_cuda(strategy, N,  type_instance, D, nb_instances_test, nb_restarts, 
                                                    budget, lambda_,
                                                    vectorIndex_th, tensor_matrix_locus,
                                                    tensor_matrix_contrib, device, verbose, pathResult + name_file_result)
    elif (type_problem == "nasbench" or type_problem=="nasbench_full"):
        list_scores = get_Score_trajectories_nasbench_cuda(objective, strategy,  nb_instances_test, budget, lambda_,  device, verbose, pathResult + name_file_result )            
                


    if args.history_context:
        generator = strategy.generator
        torch.save({
            'generator': generator.state_dict(),
            # The upstream generator keeps these layers in a plain list.
            'hidden_layers': [layer.state_dict() for layer in generator.list_hidden_layer],
            'optimizer': strategy.history_optimizer_state,
            'config': vars(args),
        }, run_logger.out/'checkpoint.pt')
    run_logger.finish()
