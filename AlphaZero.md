There have been countless articles written on AlphaZero and Monte Carlo Tree Search, so rather than explaining it again I'll devote my writing to details of the vectorized implementation. 

Before reading, I'd suggest you read the original [AlphaZero](https://arxiv.org/abs/1712.01815) paper.
I'd also recommend [this primer on Monte Carlo Tree Search](https://web.archive.org/web/20180623055344/http://mcts.ai/about/index.html), and finally [this article from Stanford walking through a toy implementation of AlphaZero](https://web.stanford.edu/~surag/posts/alphazero.html). 

These papers and articles focus on single-process AlphaZero, where state is maintained for a single instance of MCTS and a single environment. There have been numerous attempts to optimize and parallelize MCTS and AlphaZero, such as collecting batches of states within a single process prior to model inference, or distributing episode collecting across many processes (this is what was done in the AlphaZero paper, with 5000 TPUs!). Both techniques provide effective ways to scale up AlphaZero, but neither effectively take full advantage of the GPUs/TPUs already being used for model inference, as the MCTS algorithm and environment logic are both still computed with the CPU. Instead of process-based parallelism, this project uses *vectorization* to parallelize environment logic, MCTS, and model inference without data ever leaving the GPU! By encoding environment and MCTS state as multi-dimensional matrices and implementing all operations as matrix operations, every element of the AlphaZero algorithm is vectorized, meaning that instead of being constrained by CPU/GPU instances, processes, and memory, we are instead constrained by GPU memory and throughput. This means the TurboZero implementation can collect episodes and train much, much quicker than traditional implementations by vectorizing across thousands of environments and MCTS instances at once, performing each step of simulation, search, and inference across all instances at once.

Rather than try to explain the vectorized implementation in broad strokes, it'll be easier to walk through it line-by-line, explaining as we go. If you'd like to follow along, the source code can be found [here](https://github.com/lowrollr/turbozero/blob/main/core/algorithms/mcts.py).

# Implementation Details

First, let's set up a way to maintain state. We'll do so with a few PyTorch tensors.

Most tensors we create will have a 0th-dimension of size *N*, where *N* is the number of environments. All tensors maintaining state in this implementation will follow the same pattern.

Recall that Monte Carlo Tree Search maintains $Q(S)$, $N(S)$, $W(S)$, and $P(S)$ for each state $S$ in the search tree. Storing $Q(S)$ is unnessecary, since 

$Q(s) = \frac{W(s)}{N(s)}$

so we can just maintain tensors for $N(S)$, $W(S)$, and $P(S)$:

```python
# garbage node + root node + other nodes
self.total_slots = 2 + self.max_nodes 
self.p_vals = torch.zeros(
    (self.parallel_envs, self.total_slots, self.policy_size),
    dtype=torch.float32,
    device=self.device,
    requires_grad=False
)

self.n_vals = torch.zeros(
    (self.parallel_envs, self.total_slots, self.policy_size),
    dtype=torch.long,
    device=self.device,
    requires_grad=False
)

self.w_vals = torch.zeros(
    (self.parallel_envs, self.total_slots, self.policy_size),
    dtype=torch.float32,
    device=self.device,
    requires_grad=False
)
```
Each of the tensors will be of shape $(N, M, A)$, where $N$ is the number of parallel environments, $M$ is the maximum number of nodes, and $A$ is the size of the (flattened) environment action space. You can just think of $A$ as the quantity of all of the discrete actions that could possibly ever be taken in an environment. We store data for explored nodes in each environment along the 1st dimension, e.g.
```python
self.p_vals[0,1,15] 
```
yields the p-value for action_id = 15, node_id = 1, environment_index = 0.


You'll notice we allocate an extra node index (1st-dim) at index 0. We use this as a garbage index and do not store any data here. It gives us a few tricks later on.








Puct formula:

$U(s,a) = c_{puct}P(s,a)\frac{\sqrt{\sum_{b}{N(s,b)}}}{1+N(s,a)}$



Choose an action with:

$a_{t} = argmax(Q(s,a) + U(s,a))$

Adding Dirichlet Noise:

$P_{n}(S) = (P(S) * (1-d_{e})) + (Dirichlet(d_{a}) * d_{e})$


# Implementation Details 
## One Iteration

## A Note on Determinism

# Parameters
* `num_iters`: number of iterations/edges traversed before final evaluation
* `max_nodes`: memory for this many nodes is allocated -- if no memory is free, every iteration that would result in traversing to a new, unexplored node instead resets back to the root node
* `puct_coeff`: $c_{puct}$ in $U(s,a) = c_{puct}P(s,a)\frac{\sqrt{\sum_{b}{N(s,b)}}}{1+N(s,a)}$, higher values bias towards exploration instead of exploitation
* `dirichlet_epsilon`: $d_{e}$ in $P_{n}(S) = (P(S) * (1-d_{e})) + (Dirichlet(d_{a}) * d_{e})$, proportion of root policy composed of Dirichlet noise
* `dirichlet_alpha`: $d_{a}$ in $P_{n}(S) = (P(S) * (1-d_{e})) + (Dirichlet(d_{a}) * d_{e})$, magnitude of Dirichlet noise added to root policy
