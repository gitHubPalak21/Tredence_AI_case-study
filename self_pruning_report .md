# Self-Pruning Neural Network — Short Report

## Objective
Build a feed-forward classifier for CIFAR-10 where each weight has a learnable gate. During training, the model should learn to suppress unimportant weights and keep only the most useful connections.

## Method
A custom `PrunableLinear` layer replaces `torch.nn.Linear`. For each weight matrix, a same-shaped `gate_scores` tensor is learned. In the forward pass:

\[
\text{gates} = \sigma(\text{gate\_scores})
\]
\[
\text{effective weight} = \text{weight} \odot \text{gates}
\]

The model is trained with:

\[
\text{Total Loss} = \text{CrossEntropyLoss} + \lambda \cdot \text{SparsityLoss}
\]

where `SparsityLoss` is the sum of all gate values across prunable layers.

## Why L1 on sigmoid gates encourages sparsity
The sigmoid output lies between 0 and 1, so every gate represents how much of a weight is allowed to remain active. Adding an L1 penalty on these gate values makes the optimizer reduce their magnitude whenever possible. Since the classification loss still needs useful weights to stay active, the model ends up with a trade-off: important connections keep larger gates, while unimportant ones are pushed very close to zero. A larger `λ` increases pruning pressure and usually produces a sparser but less accurate model.

## Experimental setup
The script trains the model for three different `λ` values, evaluates accuracy on the CIFAR-10 test set, and computes sparsity as the percentage of gates below `1e-2`.

## Results table
Run the script to populate the numbers below from `results.csv`.

| Lambda | Test Accuracy | Sparsity Level (%) |
|---:|---:|---:|
| 1e-7 | run script | run script |
| 5e-7 | run script | run script |
| 1e-6 | run script | run script |

## Gate-value plot
The script saves `best_gate_hist.png`. A successful result should show many gates concentrated near 0, along with a second cluster of more active gates for important connections.

## Submission contents
- `self_pruning_cifar10.py`
- `results.csv`
- `results.json`
- `best_model.pt`
- `best_gate_hist.png`

