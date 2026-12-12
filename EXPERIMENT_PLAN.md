# Experiment Plan

## Question
How much does a learned CVAE improve on a physics-based EKF for multi-step player forecasting, and does the gap change with horizon?

## Contributions/Informative Results
The NBA literature reports that learned models' advantage grows at longer horizons (GroupNet's gains are larger at 4 s than at 1 s), so that's a reasonable pattern to test. If the CVAE wins mainly at longer horizons, that's a clear and honest finding.

## Important Goals
- Strong, reproducible class project with limitations stated correctly.
- Mention that a no-GAT ablation would test whether the spatial edges help. That shows you understand what your results do and don't show.

## Setup
- Data: 50 SportVU games (2015-16), 5 Hz, 10 context frames (2 s) -> 20 target frames (4 s). Ball + 10 players, x/y/z.
- Report 
- Split by game (about 35 train / 7 val / 8 test), fixed seed. Test set used once at the end.

## Model
![CVAE Architecture](figures/cvae_architecture.png)
- Graph Attention Network (GAT) Layers. 
    * Standard GNN layers use Graph Convolution Network (GCN) layers which treats every node connection equally (assuming that specific relationships don't matter).
      They are also permutation invariant meaning the ordering doesn't not matter since each node is multiplied by a small set of weights, much like a filter for CNN layers. GAT's allow the model to assign
      importance to particular edges, which is an important inductive bias since we assume in basketball that specific relationships matter for offensive decision making.  
- Probabilistic vs. Deterministic Modeling:
    * When deciding whether to use a probabilistic or deterministic model, we really have to ask one question, "Given two inputs are exactly the same, will the output be different?". 
      This one question allows us to determine if we have inherent randomness due to external factors, agent decision making making, and unobservable factors that derive a different outcome or
      we mostly have all the information we need that generates a deterministic, repeatable outcome. In basketball, despite a player faced with the same defensive scheme, teammates, and on-court decisions, they are likely 
      to make different decisions therefore, we choose a probabilistic model to find the likelihood of all possible outcomes. 
- Implement a CVAE type architecture with GAT layers as the encoder and decoder layers
    * An Autoencoder (AE) uses encoder layers to compress input data into a smaller latent, context, bottleneck layer and then reconstruct the data back to the original input dimension using the latent layer.
      The issue with standard AE's is they cannot create new, never before seen data because the latent vector learns how to compress training data really well but creates very sparse regions in the latent space.
      Variational AE (VAE) models instead output a mean and standard deviation vector instead of 1 vector to create a smooth probability distribution around that data point. This distribution allows for more creative
      new sample generations as it can blend possible latent representations together, closing the sparse gap between images in the latent space. VECTOR REPRESENTATIONS ARE RANDOMLY SAMPLED FROM THE MEAN AND STD DISTRIBUTION VECTORS SO THAT 1 CAN BE PASSED ON MEANING THAT AN INPUT CAN PRODUCE TWO DIFFERENT OUTPUTS. The loss function is reconstruction loss + weighted KL divergence penalty which forces all latent representations to overlap near a standard normal distribution. Lastly, reparameterization allows for back propagation for the random sampling step so we make the deterministic formula of (z = μ + σ × ε).
      VAEs are natively unconditional as they learns a general data distribution (latent space) and generates random samples from it (drop encoder after training, decode from just latent space) with no direct control over specific classes or traits. 
      Conditional VAE's (CVAE) add context or a "condition" to the general data distribution so there is some control of the reconstructed/decoded outputs. Conditional information y is provided alongside the data—typically to both the encoder and the decoder—so the model accounts for the condition during encoding and generation
- Positional Encoding:
    - Self Attention does not respect ordering ordering so frames need to have a positional embedding and each frame will be a Fully Connected Graph. 
    - We could also use a Gated Recurrent Unit (GRU) layer and it may make sense because, the context window is small as well as prediction window so long-range dependencies may not be as prevalent here, requires less data  than self-attention but we lose a little bit of interpretability convenience as attention weights are easy to inspect but unrolling a hidden state is not as easy.
    - GRU vs. LSTM:
        - LSTM: Has 3 gates Forget (Decides how much of cell state to keep), Input (decides how much of the input to write to the new cell state), and Output (decides how much of cell state gets put into hidden state) which produces Cell State (Long Term Memory) and Hidden State (Short Term Memory). 
        - GRU: Has 2 gates Update (a single gate that is both the input and forget gates of LSTM) and Reset (Scales how much of the past hidden state feeds into the new/candidate hidden state when rt is near 0 when the candidate ignores past hidden states) only perpetuating the hidden state. The GRU can do this because the amount of information that is written and forgotten always sums up to 1 therefore combining the forget and input gate steps and becoming more efficient since there are less steps/calculations to be done. 
    - Flattening the court vector and passing through a Linear Projection Layer is preserved which makes sense because the linear layers produce a fixed weight matrix around those time steps and learns specific weights. The problem is that each time step get's it's own weights and you are relying on enough scenarios where a specific trajectory occurs at that time step. I think in reality though, it is better to use a model that is Translation Invariant across time meaning that time steps should share weights BUT entity/space relationships should be permutation equivaraiant as players within a team share weights, and the role embedding separates ball, home, and away
      for those time steps specifically. The issue arises when:
        - Time steps have many features that blow up the weight matrix to millions or billions of parameters causing overfitting on small datasets because of the specificity. 
        - Inputs are fixed in length. 
        - Native Linear Layers are translation equivalent and flattened Linear Layers are Neither since weights are hardcoded positionally so shifting and shuffling break alignment :
            - Translation (Shifting; Keeps neighbors together but moves the pattern around in time):
                - Invariance means the model produces the exact same output even if a pattern shifts in position or time. (Same behaviors can be detected at different time steps without changing the final answer.)
                    - CNN + Global Pooling: Pooling reduces the receptive field to be able to view the entire image. 
                - Equivaraiance means that if the input pattern shifts in position or time, the output shifts in the exact same way—the feature values stay identical. (Note: It isn't just "any different output"; it is the same representation shifted by the exact same amount.)
                    - 1D/2D Convolution Layers: Slides over time points with a kernel and is local so switching neighborhoods around the picture does not effect it. 
                    - Recurrent Layers (RNN, LSTM, GRU). 
            - Permutation (Shuffling; Breaks neighbors apart and arbitrarily shuffles them):
                - Invariance means the model produces the exact same output regardless of any arbitrary shuffling of the inputs—order is completely ignored. (Ordering does not affect the output.)
                    - Mean/Max Pooling 
                - Equivaraiance means that if you shuffle the order of the inputs, the outputs are shuffled in the exact same order—each individual item's representation stays the same, just rearranged to match the new input order.
                    - Self-Attention
                    - Linear Layers
       
## Baseline
- The Baseline we chose to compare against the model is an Extended Kalman Filter. Vanilla Kalman Filters estimate hidden states of a system (i.e position, velocity, and acceleration) from a sequence of noisy sensor measurements using a linear motion   model while Extended Kalman filters handle nonlinear motion by updating a Jacobian matrix and partial derrivatives to linearlize the prediction. Kalman Filters view trajectories independently so in our case, each entity gets its own Kalman Filter estimation which allows the model to potentially be very effective at predicting the next position in the future trajectory. Although, in basketball, we know that the players are gonverned by rules and of objective of the game mostly meaning that players move wrt eachother towards a given goal of defending a basket or scoring a basket. Therefore, relationships between players matters for trajectory as players are making pre planned decisions on offensive (play design) or reacting to defensive schemes or defensive players reacting to the ball handler etc. Therefore, having a model understand these relationships may help trajectory forecasting. The issue is that the SportsVU dataset does not have these relationships labeled and it would be very tough to agree and get the relationships correct in labeling especially for historical data like this that happened 10 years ago. Therefore, we have the model learn and weight these relationships to see which ones are the most important to predicting player trajectory. 
- Kalman filters predicts hidden states in two steps:
    - Predict: Use a motion model to project the position/state at t + 1 while uncertainty grows since the model is not perfect.
    - Update: When a measurement arrives, compare it to the prediction. Blend the two with a gain that weights whichever is more reliable. If the measurement is noisy, the filter trusts the prediction more. 



## Models
|    ID    |      Model            |  Purpose    |
|    --    |       ---             |    ---      |
| Baseline | Extended Kalman Filter| Comparison  |
| Model    | CVAE w/ GAT Layers     |             |


## Metrics
**Sources**
- https://arxiv.org/html/2511.18248
- https://arxiv.org/html/2503.18589
- https://arxiv.org/pdf/1803.10892

**Calcualtions/Metrics**
- Average Displacement Error (ADE), average Euclidean error over the frames up to time t (1s = 5, 2s = 10, 3s =15, 4s = 20)
- Final Displacement Error (FDE), relative error for each individual frame measured at t (1s = 5, 2s = 10, 3s =15, 4s = 20). 
- Best-of-20: Generate 20 trajectories each containing 20 frames each then..
    - minADE@20 (Agent-wise): Calculate ADE for all 20 trajectories FOR EACH INDIVIDUAL PLAYER, pick the lowest one for each, average across all players. 
    - minFDE@20 (Agent-wise): Calculate the FDE at t = 20 FOR EACH INDIVIDUAL PLAYER, pick the lowest one, pick the lowest one for each, average across all players. 

**Plot Figures**
- Attention map of learned relationships
- Example Trajectories of Kalman Filters and Model

## Potentially Exploration/Novelty Additions
- Physics Constraints; Adding multi-modal context for better learned relationships.

## Experiments
1. Train Baseline on Sample 50 Games.
2. Train VAE on Sample 50 Games. 
3. Hyperparameter Tune on Validation Set.

Each learned model: 3 seeds, report mean and std.


