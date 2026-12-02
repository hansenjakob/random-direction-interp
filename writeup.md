# How interpretable are random neurons?

Nick Cammarata's [Neural Networks are Already Clean](https://already-clean.goodfire.com) presents a good deal of evidence indicating that MLP neurons in large models are much more interpretable than typically assumed. One of the more impressive pieces of evidence was a collection of 1000 agent-written "neuron papers" that give explanations for neurons in Qwen3-32B and Qwen3.6-35B-A3B. These papers map out the concepts that cause these neurons to activate highly, and rate them for coherence and consistency. They're pretty good at convincing you that neuron activations are meaningful, particularly if they're representative of typical neurons.

I wondered, though: how easily could we fool ourselves? If we were to choose random neurons or directions in the residual stream, how frequently would their high-magnitude activations be interpretable? I decided to test this out. I don't quite have the budget that Nick has, so I'm looking at fewer neurons with weaker agents, but I think the results are directionally correct.

I'll spoil the ending: random directions aren't really interpretable, but sometimes they're a bit more interpretable than you'd expect, and our metrics aren't always great at detecting the interpretability gap.

Before I was able to finish this analysis, Goodfire published the (first part of the) promised companion technical report, [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis). This is a much more thorough and rigorous analysis of neurons in Qwen-3.6-35B-A3B, and to be honest, if it had been published first, I probably wouldn't have done these experiments, or would have done them differently. Still, I think there are a few interesting findings here, and interpretability metrics are still far from perfect.

## Setup 

We look at a number of _units_ from Qwen3-32B; each unit is a real-valued function of the residual stream at a particular layer. The question is which types of units are interpretable, and how clearly do they differ? Units can be

- Gallery neurons (one of the 500 Qwen3-32B neurons highlighted in Nick's post)
- Randomly selected neurons
- Random directions in the residual stream
- Random directions in the MLP neuron space
- Random SwiGLU neurons (with randomly initialized gate and value vectors)

For randomly selected neurons, we also look at their component gate and value preactivations, and we'll apply random directions to the raw residual stream, a whitened residual stream, and to MLP inputs (after the layer norm). This gives a total of 9 types of units generating activations. 

Units come from layers 28, 41, and 55, which had significant numbers of neurons in the gallery—layer 28 had 14 gallery neurons, 41 had 6, and 55 had 20. I sampled 64 of each other unit type per layer.

Data is a mix of FineWeb and WildChat, with about 50 million tokens from each, in sequences of length up to 1024. Activations for 10 million tokens are kept for every unit, with 2 million of these held out for evaluation. Additionally, the activations of each unit below the first percentile and above the 99th percentile are saved for the rest of the data. To avoid attention sinks, we drop activations from the first four tokens of each document.

## Interpretation

For each unit, an interpreter agent investigated activations to form a description of its positive and negative poles. This agent can view top activating samples, take random samples at different activation magnitudes, do regex searches over the dense labeled corpus of 8M tokens, and run new prompts through the model to observe the unit's activations. For both positive and negative activation poles, it produces the following information:

- a two-sentence explanation of the tokens the unit activates on and in what contexts, meant to help a later reader predict activations
- a label indicating how coherent the activations are: "one job", "multiple related", "multiple unrelated", "no clear pattern"
- the most highly-activating prompt it was able to create
- a similar "near-miss" prompt that does not cause strong activations

Activations are notated with a rarity score $r = -\log_{10}(p)$, with $p$ the observed probability of observing an activation at least that extreme.

## Evaluation

I liked Nick's "blind maximum" task for evaluating neuron explanations. An agent is given the neuron description and tasked with constructing a single prompt that activates the neuron as strongly as possible. More interpretability tests should rely on active probing rather than passive discrimination. This is extended slightly: the agent is asked to create a prompt that should maximally activate the unit, five more prompts that should activate it but not as strongly, and five near-miss prompts that should have minimal activations.

In a more traditional interpretability test, I also asked a model to predict activations on samples of text, both on a per-token level and a per-span level. The model was asked to give scores for each sample:

- 0 = the explanation gives no reason for the unit to fire here
- 1 = weak / doubtful
- 2 = probably fires moderately
- 3 = clearly the pattern the explanation describes; should fire strongly

Since these are ordered, we can compute an ROC-AUC score for predicting activations past a given threshold. This is the probability, for a randomly sampled positive and negative example, that the positive example has a higher score than the negative one.

To keep costs low, all agents were Claude Haiku 5.5. I think a stronger model would be better at this all around: finding patterns that Haiku didn't, writing better descriptions, making more precise predictions, and creating sharper probing examples. However, I'm not sure to what extent using a stronger agent would change these results directionally; it could mostly move all interpretability scores upwards, or it could lead to a larger gap between conditions. I weakly suspect the effects would wash out and the results would be roughly the same.

Code to reproduce the experiments is [here](https://github.com/hansenjakob/random-direction-interp).

## Results

### Activation statistics are different for trained units

![Activation statistics by unit type](figures/unit_stats.png)

Actual trained SwiGLU neurons have meaningfully larger activations and kurtosis than other unit types. This seems to be partly due to the multiplicative interaction, as we don't see those effects in the gate and value preactivations, and we do see higher max activations and kurtosis from randomly initialized SwiGLU neurons.

### Trained units are more interpretable than random ones

Judge AUC scores are significantly higher for trained units than for random units. Under this metric, neurons are only a little more interpretable than their preactivations, especially the gate preactivations. The gate preactivation interpretability score sits within the confidence interval for neurons.

![Judge AUC by unit type](figures/auc_by_type.png)

If you'd like to view examples, I had Claude build [an explorer](https://hansenjakob.github.io/random-direction-interp/) that lets you access all the data: agent-written descriptions, activation examples, and judge artifacts for every unit. Forgive the complexity; I didn't have time to make something simple.

### Gallery neurons are not a uniform random sample

Under both raw activation statistics and interpretability scores, gallery neurons are substantial outliers. Whatever selection process determined the neurons featured in the post, it seems to have been biased toward neurons with high activations. Nick suggests that absolute neuron activation magnitudes are a better guide for interpretation than percentiles, so it's possible that these were sampled from a list of neurons with high maximum activations. The interpretability scores are similar to those for neurons in the top 20% of max activation magnitude per layer.

![Gallery vs sampled neurons: statistics and scores](figures/gallery_vs_neurons.png)

This is disappointing: the post claims that the neurons are "chosen randomly." There wasn't a need to cherry-pick: the other neurons are still pretty interpretable, and significantly more so than random directions. This kind of sloppiness is something that worries me about doing interpretability and safety work with heavy reliance on agents. It's easy to [get results that look superficially ok](https://www.lesswrong.com/posts/8wBN8cdNAv3c7vt6p/the-case-against-ai-control-research#The_Median_Doom_Path__Slop__not_Scheming), and hard to catch latent flaws.

The technical report doesn't have this problem: the [neuron atlas](https://www.goodfire.com/research/public_neuron_atlas) they released has a layer-stratified sample of neurons and they appear to be sampled in an unbiased way. It is still a bit suspicious that they did not investigate neurons in the shared experts, though.


### Interpret blind maximum scores with care

Trained and random units are less easily separated with blind maximum scores. On the percentile rarity scale, trained neurons have overlapping blind max confidence intervals with whitened random directions and random directions in neuron space. If we measure blind max scores as a percent of the maximum observed neuron activation (as Nick suggests) this becomes even worse, with random directions sometimes exceeding the scores for neurons. This is partly because trained neurons have significantly heavier tails, so their maximum activations are bigger outliers and it is harder to generate a prompt that reaches the tail.

![Blind max on rarity and percent-of-max scales](figures/blind_max.png)

The agents were not very good at predicting which prompt would produce the highest absolute activation: best of 6 activations over the blind max plus the other five activating prompts are consistently significantly higher than the single try. 

### Gate preactivations have asymmetric poles

The positive poles of gate preactivations are much more interpretable than their negative activations. This is unsurprising given that the negative preactivations are zeroed out by the activation function. 

![Judge AUC and one-job share by pole](figures/auc_by_pole.png)

What's more surprising is that the positive gate preactivations are more interpretable on average than positive or negative neuron activations. Part of this is an aggregation effect: for a given neuron, typically either the positive or negative pole is more interpretable, and the gate activation is a component of both poles. But even when we compare gate activations with their corresponding neuron activations, there's a trend.

![Neurons vs their gate preactivations](figures/gate_vs_neuron.png)

The effect appears to differ by layer, with layer 55 showing the most dramatic gap. The gap between blind max and near miss scores also shows a similar pattern, so it seems there is a consistent effect. (The "cross-fitted" metrics are an attempt to correct for the bias introduced by comparing the positve gate preactivations with the more interpretable value pole; the noisy estimation can result in a winner's curse. This metric splits the scored examples in half, selects the pole using the average from the first half, and scores the pole with the second half.)

I'm not drawing any strong conclusions from these results yet---I'd want to look at more layers and see how robust this is to choice of metric---but this does suggest that neurons may be less clean than their constituent parts. One way to think of gated MLP neurons is as performing a soft AND function between gate and value activations. This makes most sense if both gate and value activations are interpretable. But what we see is that gate activations are fairly interpretable, while value activations are less so; neuron activations sit in between. This makes the actual interpretable work being performed by a neuron somewhat muddier.

## The technical report

The new technical report does include some random baselines, but primarily to test neurons' predictive power and computational role, not their interpretability. Their interpretability metrics are fairly extensive (or at least expensive) and reasonably well thought out, covering activation detection, mode selection (for polysemantic neurons), firing simulation, and input synthesis. Replacing neurons with simulated versions does limited damage to model predictions, and for most neuron poles they're able to synthesize examples that exceed the maximum observed activation in a large corpus.

There are a few things that still give me pause, though. Unlike the process described in Nick's original post, their synthesis process is far from blind. The flow works like this: there is a controller agent and a group of synthesizer agents; the controller agent gets the neuron description and then writes rules for the synthesizer agents to generate activating examples. The controller agent then gets to see which examples activate the neuron and how strongly, and iterates to maximize the score. There's an information bottleneck, but there's still enough feedback to learn a lot in context. Honestly, it's a bit surprising that their synthesis scores aren't higher!

Their simulation scores also involve explicit hill-climbing on KL divergence of predictions. Again, this feels a bit over-optimized. The simulator model is Jev, and I suspect the main thing this process is doing is learning to exploit or work around the idiosyncracies of the Jev model they use for simulation. Under optimization pressure, you're more likely to find descriptions where there's a significant gap between Jev's interpretation and the modal human interpretation.

## Thoughts

Looking at activations from random neurons was a good exercise. I have been trained by Anthropic and Neuronpedia feature browsers to expect a pattern whenever I see text highlighted with per-token feature activations. Looking at random baseline activations is a good way to counteract this habit. I've gotten a better feel for what uninformative features look like, and I think I can now more quickly triage when there really isn't anything there.

Many of the random units ended up judged interpretable because of a few high-magnitude activations concentrated on specific tokens. This is reminiscent of what [Heap et al.](https://arxiv.org/abs/2501.17727) saw with SAEs trained on randomly-initialized transformers, or what [Korznikov et al.](https://arxiv.org/abs/2602.14111) found for SAEs with some parameters frozen during training. I think we still haven't found really good ways of evaluating neuron or feature interpretability. Any single metric has failure modes, and many of these failure modes are correlated. It's easy to make mistakes in both directions.

## Open questions

- How much does the strength of the interpreter model matter? Would it change the interpretability gap significantly?
- Does the interpretability gap grow with model size? Pilot runs with Qwen3-0.6B suggested a smaller interpretability gap between neurons and random directions, and larger models typically just have better representations anyway.
- How do these interpretability scores compare with those for SAE features? I didn't think to check whether there were SAEs available before starting, and it looks like the only pretrained Qwen3-32B SAE is for layer 32.
- Do random high-kurtosis directions end up more interpretable? This is similar to ICA, which some have recently suggested is a good method for finding interpretable directions in the residual stream.
- How exactly do gate and value activations interact, and how interpretable should we expect them to be?
- How do random directions look for MoE models? Are neurons in the shared experts significantly different from those in the routed experts?
- How much bias does hill-climbing add to interpretability scores? Am I right to be concerned about this?

