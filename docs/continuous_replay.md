# Replay CT-NLL

At the start of a round, freeze the behavior policy and evaluate its fresh
population. Draw a fixed set of replay endpoints from previously evaluated
elites. The teacher conditions an elite prior on strict raw-fitness
improvement over each fresh anchor. The default prior is signed rank with
average ranks for ties and temperature 0.5. Hamming inverse-density and
retained-mass margin options remain available.

Each Adam step combines fresh per-variable PPO, behavior-to-live prefix KL
and replay endpoint NLL. Replay NLL and KL are averaged over variables.
Clipping is enabled at 0.2 by default. PPO actor, replay NLL and KL have
independent coefficients, and the entropy coefficient defaults to zero.

The default preset uses population 10, 50 Adam steps per population, learning
rate 0.001, categorical uniform mix 0.01, hidden 20, one layer and no latent.
The archive retains a pool of 512 unique encodings with a top-128 elite view.
Each eligible anchor draws two endpoints once per round. The current
population is inserted into the archive after updates. Repeated evaluations
continue to follow the selected benchmark's oracle semantics.
