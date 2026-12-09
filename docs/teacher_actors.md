# Sampled-endpoint teacher NLL

Select `--algorithm teacher-nll`. The threshold classifier receives a
candidate encoding and the anchor's fitness threshold. Its label is strict
fitness improvement. The pairwise classifier receives two encodings and the
margin. Its label is inclusive margin improvement. Both fit their BCE model
incrementally on evaluated history and keep the solution-key validation split.
Only oracle-evaluated populations enter classifier history.

Each round freezes the behavior policy, classifier and one candidate panel.
The teacher target has prior `p0` and score `s`. For a candidate drawn from
proposal `g`, the unnormalized log weight is
`log(p0) - log(g) + log(s)`. Normalize independently per anchor. Matching
target and proposal cancel. The default score is the classifier probability.
Power and exponential score transforms are selectable. Threshold scoring
defaults to explicit additive smoothing of 0.0001. Pairwise scoring defaults
to no smoothing.

Resample endpoints with replacement on every actor epoch and backpropagate
their joint NLL, averaged over the endpoint draws. Keep duplicate draw
multiplicity. This estimates the panel-weighted forward-KL objective and
uses finite-panel self-normalized importance weights. Prefix KL sums over
variables and averages over fresh anchors. Fresh PPO is available during
warmup and fallback. The active teacher update uses endpoint NLL and prefix KL.

The warmup-range margin defaults to a linear decay from 10% to 2% of the
frozen warmup range. Invalid NAS encodings are excluded from that range.
With this schedule, anchors with no candidate predicted positive are skipped.
A round with no valid teacher logs its chosen fallback. The optional audit
uses separate oracle calls and a separate RNG and never feeds its fitness
back to training, the evaluated archive or best-so-far.
