
import torch
from eda_strategies.Abstract_EDA import Abstract_EDA

import numpy as np
from torch.distributions import kl_divergence

from utils.rl_eda_utils import RL_EDA_generator, OrderGenerator, LearnedOrderGenerator, MatrixSampler

from torch.distributions import Categorical

import torch.nn.utils.prune as prune
import copy

class RL_EDA(Abstract_EDA):

    def __init__(self, N,  lambda_, alpha, beta,  device, typeModel, numberHiddenLayersG, nh, isUnivariate, dropoutGen, dropoutTrain, withoutCausalMaskTraining, dim_variables, learnDAG, noise_rescale, modeCritic, shareParameters, nb_train, coeff_dropout, mode_gibbs_sampling, nb_sampling_gibbs):

        Abstract_EDA.__init__(self, N, lambda_, device)

        self.typeModel = typeModel
        self.isUnivariate = isUnivariate
        self.dim_variables = dim_variables

        if dim_variables is not None:
            self.max_dim = max(dim_variables)

        self.cpt = 0

        self.numberHiddenLayersG = numberHiddenLayersG

        self.nh = nh

        self.nb_train = nb_train
        self.lambda_ = lambda_
        
        self.epsilon = 0.001
        self.first_threshold = torch.nn.Threshold(self.epsilon, self.epsilon)
        self.second_threshold = torch.nn.Threshold(- 1 + self.epsilon, - 1 + self.epsilon)
        
        self.weights = torch.tensor(np.linspace(-1, 1, num=self.lambda_)).to(self.device)

        self.knownDAG = None
        self.knownOrder = None

        self.sameDagTraining = False
        
        self.beta = beta
        self.dropoutGen = dropoutGen
        self.dropoutTrain = dropoutTrain
        
        self.learnDAG = learnDAG
        
        self.noise_rescale = noise_rescale
        
        self.withoutCausalMaskTraining = withoutCausalMaskTraining
        
        self.modeCritic = modeCritic
        
        self.alpha = alpha

        self.shareParameters = shareParameters

        self.coeff_dropout = coeff_dropout

        self.mode_gibbs_sampling = mode_gibbs_sampling

        self.nb_sampling_gibbs = nb_sampling_gibbs



    def setKnownDAG(self, knownDAG):
        
        self.knownDAG = knownDAG
        
    

    def setKnownOrder(self, knownOrder):
        
        self.knownOrder = knownOrder
    

    def setSameDagTraining(self):
        
        self.sameDagTraining = True
        
            

    def reset_learned_parameters(self, nb_instances):


        self.nb_instances = nb_instances
        # OLCO preference replay v1
        preference = getattr(self, 'preference_replay', None)
        if preference is not None:
            preference.reset(nb_instances)

        if(self.typeModel == "Linear"):
            self.generator = RL_EDA_generator((self.nb_instances, self.lambda_, self.N), -1, self.lambda_,cat_sizes= self.dim_variables,  linear=True).to(self.device)
        elif(self.typeModel == "NeuralNet"):
            self.generator = RL_EDA_generator((self.nb_instances, self.lambda_, self.N), self.nh,self.lambda_,skeleton=None,cat_sizes= self.dim_variables,linear=False, numberHiddenLayersG=self.numberHiddenLayersG, device=self.device, shareParameters=self.shareParameters).to(self.device)

        self.generator.reset_parameters()
        if hasattr(self,'history_settings'):
            from history_context import HistoryContext
            self.generator.history = HistoryContext(nb_instances,self.N,
                max(self.dim_variables) if self.dim_variables is not None else 2,
                self.nh,*self.history_settings).to(self.device)


        if (self.modeCritic):

            self.critic = RL_EDA_generator((self.nb_instances, self.lambda_, self.N), self.nh,self.lambda_,skeleton=None,cat_sizes= self.dim_variables,linear=False, numberHiddenLayersG=self.numberHiddenLayersG, device=self.device, modeCritic=True, shareParameters=self.shareParameters).to(self.device)
            self.critic.reset_parameters()

        if(self.learnDAG):
            self.orderGenerator = LearnedOrderGenerator(self.device,  nb_instances, self.lambda_, self.N, self.noise_rescale).to(self.device)
            self.orderGenerator.reset_parameters()

        else:

            self.orderGenerator = OrderGenerator(self.device,  nb_instances, self.lambda_, self.N).to(self.device)


            if(self.knownDAG != None):
                self.orderGenerator.setKnownDAG(self.knownDAG)

            if(self.knownOrder != None):
                self.orderGenerator.setKnownOrder(self.knownOrder)

        if(self.coeff_dropout == 1):
            if(self.dropoutGen != 0.0):
                self.tensor_proba_mask_gen = torch.tensor(np.ones((self.nb_instances, self.lambda_, self.N, self.N))* (1-self.dropoutGen)).to(self.device).float()

            if(self.dropoutTrain != 0.0):
                self.tensor_proba_mask_train = torch.tensor(np.ones((self.nb_instances, self.lambda_, self.N, self.N))* (1-self.dropoutTrain)).to(self.device).float()
            
        if(self.withoutCausalMaskTraining):
            self.fullMask = 1 - torch.eye(self.N,self.N)
            self.fullMask = self.fullMask.unsqueeze(0).unsqueeze(1).repeat([nb_instances, self.lambda_, 1, 1]).to(self.device)       

        self.different_number_of_categories = False
        self.mask_categorical = False
        
        
        if (self.dim_variables is not None):
            
            if(len(set(self.dim_variables))!=1):
                
                self.different_number_of_categories = True

                self.mask_categorical = torch.zeros(self.N, self.max_dim)
                self.mask_categorical2 = torch.ones(self.N, self.max_dim)

                for idx, dim in enumerate(self.dim_variables):
                    self.mask_categorical[idx, dim:] = -float("inf")
                    self.mask_categorical2[idx, dim:] = 0

                self.mask_categorical = self.mask_categorical.unsqueeze(0).unsqueeze(0).repeat([nb_instances, self.lambda_, 1, 1]).to(self.device)
                self.mask_categorical2 = self.mask_categorical2.unsqueeze(0).unsqueeze(0).repeat([nb_instances, self.lambda_, 1, 1]).to(self.device)

            

    



    def sample_solutions(self):
        history = getattr(self.generator,'history',None)
        if history is not None:
            with torch.no_grad():
                history.snapshot()
                history.cached = history()


        if (self.coeff_dropout < 1):

            self.tensor_proba_mask_gen = torch.tensor(
                    np.ones((self.nb_instances, self.lambda_, self.N, self.N)) * (1 - self.dropoutGen)).to(
                    self.device).float()

            self.tensor_proba_mask_train = torch.tensor(
                    np.ones((self.nb_instances, self.lambda_, self.N, self.N)) * (1 - self.dropoutTrain)).to(
                    self.device).float()

            self.dropoutGen = self.dropoutGen*self.coeff_dropout
            self.dropoutTrain = self.dropoutTrain * self.coeff_dropout


        with torch.no_grad():


            new_pop = torch.zeros((self.nb_instances, self.lambda_, self.N)).to(self.device)


            cpt_epoch_sampling = 0

            while(True):

     

                order_variables, dag = self.orderGenerator.get_order(False)

                if (self.mode_gibbs_sampling):
                    A = torch.ones(self.N,self.N) - torch.eye(self.N)
                    dag = A.unsqueeze(0).unsqueeze(0).repeat([self.nb_instances, self.lambda_,1,1]).to(self.device)

                order_variables = order_variables.long().data




                self.DAG = dag.long().data



                if(self.isUnivariate == 1):
                    self.DAG.zero_()


                if(self.dropoutGen != 0.0):

                    B = torch.bernoulli(self.tensor_proba_mask_gen)
                    self.mask_gen =  self.DAG.data*B
                else:
                    self.mask_gen = self.DAG




                for i in range(0, self.N):


                    DAG_input = self.mask_gen.gather(3, order_variables[:, :, i].unsqueeze(2).data.unsqueeze(3).repeat(1, 1, self.N, 1))


                    if (self.different_number_of_categories):
                        mask_output = self.mask_categorical.gather(2, order_variables[:, :, i].unsqueeze(2).data.unsqueeze(3).repeat(1, 1, 1, self.max_dim)).squeeze(2)
                        mask_output2 = self.mask_categorical2.gather(2, order_variables[:, :, i].unsqueeze(2).data.unsqueeze(3).repeat(1, 1, 1, self.max_dim)).squeeze(2)
                    else:
                        mask_output = None


                    probas = self.generator(new_pop, DAG_input.squeeze(-1),  mask_output, order_variables[:, :, i])

                    probas = self.first_threshold(probas)
                    probas = - self.second_threshold(-probas)

                    if history is not None:
                        if i == 0:
                            self.history_rollout_probs = probas.new_empty(new_pop.shape + probas.shape[2:])
                        column = order_variables[:, :, i, None]
                        if self.dim_variables is not None:
                            column = column.unsqueeze(-1).expand(-1,-1,-1,probas.shape[-1])
                        self.history_rollout_probs.scatter_(2,column,probas.unsqueeze(2))

                    if (self.different_number_of_categories):
                        probas = probas*mask_output2




                    if(self.dim_variables is not None):

                        categorical_dist = Categorical(probas)
                        variable_ouput = categorical_dist.sample().float()

                    else:
                        variable_ouput = torch.bernoulli(probas)




                    new_pop.scatter_(2, order_variables[:, :, i].unsqueeze(2), variable_ouput.unsqueeze(2))

                cpt_epoch_sampling += 1

                if(self.mode_gibbs_sampling):
                    if(cpt_epoch_sampling == self.nb_sampling_gibbs):
                        break;
                else:
                    break;





        return new_pop.unsqueeze(3).data
    


    def toString(self):

        return "Strategy_RL_EDA_"




    def updateDistribution(self, solutionList, scoreList):
        history = getattr(self.generator,'history',None)



        if(self.modeCritic):

            critic_optimizer = torch.optim.Adam(list(self.critic.parameters()), lr=0.001)

            pbar = range(self.nb_train)

            for epoch in pbar:

                critic_optimizer.zero_grad()

                value_critic = self.critic(solutionList.data.squeeze(), self.DAG, self.mask_categorical)


                
                error = (value_critic - scoreList.unsqueeze(2))**2

                mse_loss = torch.mean(error)
                mse_loss.backward()

                critic_optimizer.step()



        sorted, indices = torch.sort(scoreList, dim=1)



        input_pop = (solutionList.squeeze(3)).gather(1, indices.unsqueeze(2).repeat([1, 1, self.N])).detach()
        target = input_pop.data
        
        sorted_dag = self.DAG.gather(1, indices.unsqueeze(2).unsqueeze(3).repeat([1, 1, self.N, self.N])) 
        
        # Rollout gathers a target column from [source, target]; packed scoring
        # needs one row per target so it sees the same sampled prefix.
        sorted_mask_gen = self.mask_gen.gather(1, indices[:, :, None, None].expand_as(self.mask_gen)).transpose(-1, -2)





        sade_optimizer = torch.optim.Adam(list(self.generator.parameters()), lr=0.001)

   
        with torch.no_grad():

            if history is None:
                init_distributions = self.generator(input_pop.data, sorted_mask_gen, self.mask_categorical).data
                init_distributions = self.first_threshold(init_distributions)
                init_distributions = - self.second_threshold(-init_distributions)
            else:
                rollout_probs = self.history_rollout_probs
                rows = indices.unsqueeze(-1)
                if self.dim_variables is not None:
                    rows = rows.unsqueeze(-1)
                init_distributions = rollout_probs.gather(1,rows.expand_as(rollout_probs))
                del self.history_rollout_probs


            if (self.dim_variables is not None):

                proba_action_init = init_distributions.gather(3, target.unsqueeze(3).long()).squeeze(3)

            else:
                proba_action_init = torch.where(target == 1, init_distributions, 1 - init_distributions)


        pbar = range(self.nb_train)



        if(self.learnDAG):
            orderGenerator_optimizer = torch.optim.Adam(list(self.orderGenerator.parameters()), lr=0.01)


        preference = getattr(self, 'preference_replay', None)
        if preference is not None:
            preference.select(self, input_pop, sorted)
        clip = getattr(self, 'grad_clip', 0.)
        # OLCO population pairing v1
        pairing = getattr(self, 'population_pairing', None)
        # OLCO epoch pairing v2
        if pairing is not None:
            # OLCO pairing cost v3
            pairing.begin_population(self, input_pop, sorted, sorted_mask_gen, init_distributions, proba_action_init)
        matched_masks, pairing_metrics = (pairing.match(self, input_pop)
            if pairing is not None and pairing.refresh == 'population' else (None, {}))
        self.last_pairing_metrics = pairing_metrics

        for epoch in pbar:

            sade_optimizer.zero_grad()
            if history is not None:
                history.cached = None
            
            if(self.learnDAG):
                orderGenerator_optimizer.zero_grad()

            if pairing is not None and pairing.mode != 'independent' and pairing.refresh == 'epoch' and epoch % pairing.refresh_every == 0:
                matched_masks, pairing_metrics = pairing.match(self, input_pop, epoch=epoch,
                                                               cost_generator=pairing.cost_generator)
                self.last_pairing_metrics = pairing_metrics
            # OLCO soft coupling v1
            if pairing is not None and pairing.mode == 'sinkhorn-soft':
                from utils.ot_pairing import soft_loss
                global_loss, d_kl, _ = soft_loss(self, input_pop, proba_action_init,
                    init_distributions, self.weights, matched_masks,
                    getattr(self, 'soft_coupling_chunk_size', 1), backward=True)
                if clip:
                    torch.nn.utils.clip_grad_norm_(self.generator.parameters(), clip)
                sade_optimizer.step()
                continue
            if matched_masks is not None:
                dag = matched_masks
            elif(self.sameDagTraining):
                
                dag = sorted_dag.data
                
            else:
                order_variables, drawn_mask = self.orderGenerator.get_order(True)
                dag = drawn_mask
            
            if(self.withoutCausalMaskTraining):
                dag = self.fullMask.data

            if(self.dropoutTrain != 0.0):
                
                B = torch.bernoulli(self.tensor_proba_mask_train)
                dag = dag*B
            
            if (self.mode_gibbs_sampling):
                A = torch.ones(self.N,self.N) - torch.eye(self.N)
                dag = A.unsqueeze(0).unsqueeze(0).repeat([self.nb_instances, self.lambda_,1,1]).to(self.device)

            
            if(self.isUnivariate == 1):
                dag.zero_()  
                
                
            probas_g = self.generator(input_pop.data, dag, self.mask_categorical)
            probas_g = self.first_threshold(probas_g)
            probas_g = - self.second_threshold(-probas_g)

            generated_probas = probas_g


            if (self.dim_variables is not None):
                generated_probas_action = generated_probas.gather(3, target.unsqueeze(3).long()).squeeze(3)
            else:
                generated_probas_action = torch.where(target == 1, generated_probas,
                                                    1 - generated_probas)


            ratio = -generated_probas_action / proba_action_init.data

            if (self.modeCritic):

  

                critic_value = self.critic(input_pop.data, dag, self.mask_categorical)
                
                avantage = (sorted.unsqueeze(2) - critic_value)*self.alpha
                
                
                weighted_loss = ratio*avantage

            else:
                weighted_loss = torch.transpose(ratio, 1, 2) * self.weights


            d_kl = kl_divergence(torch.distributions.bernoulli.Bernoulli(probs=init_distributions.data),
                                         torch.distributions.bernoulli.Bernoulli(probs=generated_probas)).mean()


                                         
            global_loss = torch.mean(weighted_loss)  + self.beta * d_kl

            if preference is not None:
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
            if history is not None and epoch==self.nb_train-1:
                history_grad_norm = history.grad_norm()
            if clip:
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), clip)
            sade_optimizer.step()
            
            
            if(self.learnDAG):

                orderGenerator_optimizer.step()
         


        if pairing is not None and pairing.mode != 'independent' and pairing.refresh == 'epoch':
            self.last_pairing_metrics = pairing.finish_epochs()

        # OLCO soft final loss v1
        if pairing is not None and pairing.mode == 'sinkhorn-soft':
            with torch.no_grad():
                global_loss, d_kl, _ = soft_loss(self, input_pop, proba_action_init,
                    init_distributions, self.weights, matched_masks,
                    getattr(self, 'soft_coupling_chunk_size', 1), backward=False)

        if pairing is not None and pairing.mode == 'sinkhorn-soft':
            self.last_pairing_metrics['pairing_live_pairs'] = input_pop.shape[0]*input_pop.shape[1]**2*self.nb_train
            self.last_pairing_metrics['soft_coupling_chunk_size'] = getattr(self, 'soft_coupling_chunk_size', 1)

        # OLCO structured logging v1
        self.last_update_metrics = {'policy_loss': global_loss.detach().item(), 'kl': d_kl.detach().item()}
        if history is not None:
            self.last_update_metrics.update(history.metrics(),history_encoder_grad_norm=history_grad_norm)
            history.observe(input_pop,sorted)
            self.history_optimizer_state = sade_optimizer.state_dict()
        if preference is not None:
            preference.finish(self, input_pop, sorted)
