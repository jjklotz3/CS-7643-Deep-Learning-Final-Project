import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.data import Data
import random

def create_graph(x, device):
    """
    GAT layers need two inputs: a feature vector for each node, and the list of edges that says which nodes can pass messages to each other. 
    We flatten the input to a node table of shape [B*T*11, 3], with one row per player per frame. 
    We then build edge_index, a fully connected graph of 11 nodes for each frame, with node numbers offset so that frames stay separate. 
    Each frame's players attend only to each other, which captures spatial relationships but has no knowledge of neighboring, temporal dispositions.
    Edges here are unidirectional meaning that an edge only attends 1 shared entity connection (i.e A ==> B and B ==> A are separate).
    Each entity has 3 edges, sender (source), receiver (target), and self-loop (self). Having unidirectional connections allows players to attend each other 
    independently because each edge gets a separate attention weight matrix rather than forcing a symmetric relationship or shared attention matrix. 
    For example, an offensive player may focus heavily on the defender guarding them, while that defender, playing zone, spreads attention across several offensive players.
    We add a self-loop edge at each node so that a node can attend itself and update its own representation over time rather than ONLY relying on other nodes/entities to do so. 
    
    
    Node Values are the x,y,z coordinates of each player in a frame [11, 3]. 
    Edge Values are the connections between each player in a frame [2, 121].
        row 0:
            - (source/sender) are all the edges connections that the current node is attending to (10 Edges Sending Out Information TO Other Entity Nodes, 1 Edge Sending out Information TO itself (self loop)). 
            - Connection pairs in the adjacency matrix are repeated NODE values since it pairs the current node with all other nodes.
        row 1 
            - (target/receiver) are all the edges connections that the current node is attending from other nodes (Receiving Information FROM 10 Other Entity Nodes, 1 Edge Receiving Information FROM itself (self loop)).
            - Connection pairs in the adjacency matrix are repeated CYCLED values since it pairs the all other nodes with the current node.
        
        - example of 3 players in a frame:
            player:   0   1   2   3   4   5   6   7   8
            sender:   0   0   0   1   1   1   2   2   2
            receiver: 0   1   2   0   1   2   0   1   2
            
            meaning: Sender Player 0→ Player 0, Player 0 → Player 1, Player 0 → Player 2 
                     Receiver Player 0 → Player 0,  Player 1 → Player 0,  Player 2 → Player 0
    args:
        x: Context vector of size [B, T, 11, 3]
    output:
        node_values: Node Value Table of size [B*T*11, 3]
        edge_index: Edge Value Table of size [2, B*T*121]
    """
    
    # Get dimensions of context vector
    B, T, N, P = x.shape
    device = x.device
    
    # Create Node Value Table
    node_values = x.reshape(B * T * N, P) # Creates a node table where each node has positional coordinates of size 3
    
    # Create Edge Value Table
    # First create the source and target edges for each node including itself
    
    index_arr = torch.arange(N, device=device)
    source = index_arr.repeat_interleave(N) # Repeated Values for 11 Entities for 1 Frame
    target = index_arr.repeat(N) # Repeated Cycle for 11 Entities for 1 Frame
    frame_id = torch.arange(B * T , device=device).repeat_interleave(N * N)  # Expand Edge Dimension (NxN) for all independent frames (B*T) or number of graphs
    offset = frame_id * N # Divide graphs individually by creating an index offset for each frame to the model understands which indexes in the edge list belong to which frame. 
    source = source.repeat(B * T) + offset # Apply offset dividing graphs
    target = target.repeat(B * T) + offset # Apply offset dividing graphs
    edge_values = torch.stack([source, target], dim=0)  # Stack to create final edge map creating fully connected unidirectional edge graphs for the GAT layer to understand. 
    
    return node_values, edge_values

class PosteriorEncoder(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=400, latent_dim=20, heads=1, dropout=0.0):
        super(PosteriorEncoder, self).__init__()

        """
            
            input_dim: dim of frame [Batch, Timesteps, Entities, x,y,z Coordinates] = [B, T, 11, 3]
            Spatial Layers: Graph Attention Networks to Learn Relationships between Entities in a Frame
                - we use one GAT layer to learn how entities react to each other in a single frame. We don't need individual GAT layers for each frame because the relationship rules are translation invariant.
                - They are permutation equivaraiant meaning that shuffling the nodes around will create the same ordering as the shuffled input.
                - A Fully Connected Graph will be created for each frame and the attention will weight the edges between the nodes where higher weights between nodes indicate stronger influence on the next move. 
            Temporal Layers: GRU to Learn Relationships between Frames in a Sequence
                - Only use one GRU layer since the hidden state is passed from frame to frame. The GRU will learn how the entities react to each other over time.
                - The nn.GRU() module will loop through all of the frames for us internally so we do not need to make a separate loop across time steps. 
                - We use independent GRU layers for each entity instead of self attention because:
                    - GRU's require less parameters than self-attention and for smaller datasets, we risk overfitting with self-attention. 
                    - We can directly initialize the decoder GRU with the hidden state of the encoder allowing for sampled z and hidden state to concatenate cleanly for reconstruction. 
                    - GRU simply keeps the temporal structure together while we study how relationships between entities can effect player positions despite temporal changes potentially effecting this as well. 
                    
            CVAE Initial Architecture Paper https://proceedings.neurips.cc/paper_files/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf
            Papers with Similar Architectures and Similar Goals: 
                https://arxiv.org/html/2204.08770v2 is the closest. It uses a graph over agents to capture interactions, then feeds those representations into a CVAE that predicts trajectories. It reports results on NBA SportVU with minADE20 and minFDE20. Its code and preprocessed NBA data are at MediaBrain-SJTU/GroupNet. The main difference is that it uses hypergraphs, which model groups of agents, not just pairs.
                https://arxiv.org/html/2001.03093v5 builds a graph over agents and uses a CVAE with a bidirectional LSTM to encode the future and a GRU decoder. Its latent variable is discrete, not Gaussian, and its decoder outputs dynamically feasible controls.
                https://openaccess.thecvf.com/content_ECCV_2018/papers/Panna_Felsen_Where_Will_They_ECCV_2018_paper.pdf uses a CVAE on NBA player and ball tracking from the 2015/16 season, conditioned on observed history and on the identities of players. It predates graph-based methods, so it has no GAT or GNN layers.
            
            Using the GroupCVAE paper, they use a ContextEncoder and Future Encoder to separate the processes. ContextEncoder creates the embedding for the past trajectories and the PosteriorEncoder creates the latent space for the future trajectories. 
            While ContextEncoder and PosteriorEncoder share the same embedding architecture, they are separate because they are solving for two different tasks. PosteriorEncoder is trying to find the best latent space to predict future trajectories and ContextEncoder is
            is trying to find how to best embed the past trajectories to predict future trajectories where the best set of weights may not be the same for both tasks. Also, it makes it easier to stay true to the VAE principle of dropping the encoder after training
            where we can just make our generate or inference function use the ContextEncoder and completely drop the PosteriorEncoder. 
            
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.heads = heads
        self.dropout = dropout
        
        self.gat_in = GATv2Conv(in_channels = self.input_dim, out_channels=self.hidden_dim // self.heads, heads=self.heads, dropout=self.dropout, add_self_loops=False)
        self.leakyrelu = nn.LeakyReLU()
        self.gru = nn.GRU(input_size=self.hidden_dim, hidden_size=self.hidden_dim, batch_first=True)
        self.mean = nn.Linear(in_features=hidden_dim, out_features=latent_dim)
        self.var = nn.Linear(in_features=hidden_dim, out_features=latent_dim)

    def forward(self, x):   
        """ forward pass for vae encoder.
            args: 
                x: Context vector of size [B, T, 11, 3]

            outputs:
                mu:  [B, 11, latent]
                logvar:  [B, 11, latent]
        """
        
        B, T, N, _ = x.shape
        mu, logvar = None, None
        
        # 1. Build Graph for GAT Layer
        node_values, edge_values = create_graph(x, x.device)
        
        # 2. Pass through GAT Layer
        gat_out = self.leakyrelu(self.gat_in(node_values, edge_values)) # [B*T*11, hidden]
        
        # 3. Pass Through GRU Layer
        # Need to reshape GAN back to original shape with positions being encoded as hidden dimension and then create a hidden state for entity trajectory individually
        gat_reshape = gat_out.view(B, T, N, -1).permute(0, 2, 1, 3)       # [B, 11, T, hidden]
        gat_reshape = gat_reshape.reshape(B * N, T, -1)                   # [B*11, T, hidden]
        _, gru_out = self.gru(gat_reshape)                                # [1, B*11, hidden]
        prior_trajectories = gru_out.squeeze(0).view(B, N, -1)           # [B, 11, hidden]
        
        # 4. Create Mean and Variance for Latent Space
        mu = self.mean(prior_trajectories)
        logvar = self.var(prior_trajectories)

        return mu, logvar

class ContextEncoder(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=400, heads=1, dropout=0.0):
        super(ContextEncoder, self).__init__()

        """
            
            input_dim: dim of frame [Batch, Timesteps, Entities, x,y,z Coordinates] = [B, T, 11, 3]
            Spatial Layers: Graph Attention Networks to Learn Relationships between Entities in a Frame
                - we use one GAT layer to learn how entities react to each other in a single frame. We don't need individual GAT layers for each frame because the relationship rules are translation invariant.
                - They are permutation equivaraiant meaning that shuffling the nodes around will create the same ordering as the shuffled input.
                - A Fully Connected Graph will be created for each frame and the attention will weight the edges between the nodes where higher weights between nodes indicate stronger influence on the next move. 
            Temporal Layers: GRU to Learn Relationships between Frames in a Sequence
                - Only use one GRU layer since the hidden state is passed from frame to frame. The GRU will learn how the entities react to each other over time.
                - The nn.GRU() module will loop through all of the frames for us internally so we do not need to make a separate loop across time steps. 
                - We use independent GRU layers for each entity instead of self attention because:
                    - GRU's require less parameters than self-attention and for smaller datasets, we risk overfitting with self-attention. 
                    - We can directly initialize the decoder GRU with the hidden state of the encoder allowing for sampled z and hidden state to concatenate cleanly for reconstruction. 
                    - GRU simply keeps the temporal structure together while we study how relationships between entities can effect player positions despite temporal changes potentially effecting this as well. 
                    
            CVAE Initial Architecture Paper https://proceedings.neurips.cc/paper_files/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf
            Papers with Similar Architectures and Similar Goals: 
                https://arxiv.org/html/2204.08770v2 is the closest. It uses a graph over agents to capture interactions, then feeds those representations into a CVAE that predicts trajectories. It reports results on NBA SportVU with minADE20 and minFDE20. Its code and preprocessed NBA data are at MediaBrain-SJTU/GroupNet. The main difference is that it uses hypergraphs, which model groups of agents, not just pairs.
                https://arxiv.org/html/2001.03093v5 builds a graph over agents and uses a CVAE with a bidirectional LSTM to encode the future and a GRU decoder. Its latent variable is discrete, not Gaussian, and its decoder outputs dynamically feasible controls.
                https://openaccess.thecvf.com/content_ECCV_2018/papers/Panna_Felsen_Where_Will_They_ECCV_2018_paper.pdf uses a CVAE on NBA player and ball tracking from the 2015/16 season, conditioned on observed history and on the identities of players. It predates graph-based methods, so it has no GAT or GNN layers.
            
            Using the GroupCVAE paper, they use a ContextEncoder and Future Encoder to separate the processes. ContextEncoder creates the embedding for the past trajectories and the PosteriorEncoder creates the latent space for the future trajectories. 
            While ContextEncoder and PosteriorEncoder share the same embedding architecture, they are separate because they are solving for two different tasks. PosteriorEncoder is trying to find the best latent space to predict future trajectories and ContextEncoder is
            is trying to find how to best embed the past trajectories to predict future trajectories where the best set of weights may not be the same for both tasks. Also, it makes it easier to stay true to the VAE principle of dropping the encoder after training
            where we can just make our generate or inference function use the ContextEncoder and completely drop the PosteriorEncoder. In the decoder, we can concatenate the vectors to create a [B, T, hidden + latent] representation. 
            
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout = dropout
        
        self.gat_in = GATv2Conv(in_channels = self.input_dim, out_channels=self.hidden_dim // self.heads, heads=self.heads, dropout=self.dropout, add_self_loops=False)
        self.leakyrelu = nn.LeakyReLU()
        self.gru = nn.GRU(input_size=self.hidden_dim, hidden_size=self.hidden_dim, batch_first=True)

    def forward(self, x):   
        """ forward pass for vae encoder.
            args: 
                x: Context vector of size [B, T, 11, 3]

            outputs:
                prior_trajectories:  [B, 11, hidden]
        """
        
        B, T, N, _ = x.shape
        
        # Last ground truth position saved for decoder used for teacher forcing. 
        last_pos = x[:, -1, :, :]  # [B, 11, 3]
        
        # 1. Build Graph for GAT Layer
        node_values, edge_values = create_graph(x, x.device)
        
        # 2. Pass through GAT Layer
        gat_out = self.leakyrelu(self.gat_in(node_values, edge_values)) # [B*T*11, hidden]
        
        # 3. Pass Through GRU Layer
        # Need to reshape GAN back to original shape with positions being encoded as hidden dimension and then create a hidden state for entity trajectory individually
        gat_reshape = gat_out.view(B, T, N, -1).permute(0, 2, 1, 3)       # [B, 11, T, hidden]
        gat_reshape = gat_reshape.reshape(B * N, T, -1)                   # [B*11, T, hidden]
        _, gru_out = self.gru(gat_reshape)                                # [1, B*11, hidden]
        prior_trajectories = gru_out.squeeze(0).view(B, N, -1)           # [B, 11, hidden]

        return prior_trajectories, last_pos

class Decoder(nn.Module):
    def __init__(self, latent_dim=20, hidden_dim=400, output_dim=3, trajectory_len = 20, heads=1, dropout=0.0):
        super(Decoder, self).__init__()
        """ 
        Decoder samples a single trajectory containing trajectory_len frames/time steps for each entity. We use an autoregressive technique by feeding the previous frame prediction back into the context vector so we get smoother, 
        physically trajectories. To do this, we use a single GRU cell layer instead of the layer that manual does the looping over time steps for us. 
        
        For noisy predictions, we have two options for embedding:
           - Sliding window on PastEncoder: Re-run PastEncoder at every step on a window containing both ground-truth and predicted frames (one shared encoder, mixes clean and noisy inputs).
           - Separate decoder embedding (GRUCell): Run PastEncoder once on the 10 ground-truth frames, then let the decoder use its own pos_embed + GRUCell to step through the 20 predicted frames (standard CVAE setup, keeps clean vs. predicted inputs separate).
        
        Trajecteron++ (https://arxiv.org/html/2001.03093v5) and SOCIAL GAN (https://ar5iv.labs.arxiv.org/html/1803.10892) use separate decoder embeddings and we will do so as well so we can implement teacher forcing during training with scheduled sampling overtime.
        We do this so the model can converge faster and is more stable early on in training but we quickly remove that barrier so the model learns how to correct its own mistakes and not rely solely on the ground-truth inputs. Scheduled sampling works by flipping a coin
        at x probability that the prediction/time step will be shown the ground-truth or it makes a prediction entirely on its own. 
        
        """
        
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.heads = heads
        self.dropout = dropout
        self.trajectory_len = trajectory_len # Number of frames to sample for each trajectory.
        
        # We need a linear projection layer to take the concatenated feature representation from the context encoder and latent variable z to get back to the [B, T, hidden] dimension
        self.linear_projection = nn.Linear(self.hidden_dim + self.latent_dim , self.hidden_dim)
        self.pred_embed = nn.Linear(self.output_dim, self.hidden_dim)
        self.act1 = nn.LeakyReLU()
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)  # We use GRU cell here since the decoder size will be variable until we reach the end of the sequence (20 frames). 
        self.gat_in = GATv2Conv(in_channels = self.hidden_dim, out_channels= self.hidden_dim // self.heads, heads=self.heads, dropout=self.dropout, add_self_loops=False)
        self.out = nn.Linear(self.hidden_dim, self.output_dim )

    def forward(self, context, z, last_pos, y = None, teacher_forcing_ratio=0.0):
        """ 
        args: 
            z: Context Prior Trajectory Embedding [B, 11, hidden]
            z: Latent Representation vector [B, 11, latent]
        outputs:
            prior_trajectories:  [B, 11, hidden]
        """
        
        B, N, D = context.shape
        _, edge_values = create_graph(torch.empty(B, 1, N, D, device=context.device), context.device)
        hidden_state = self.act1(self.linear_projection(torch.cat([context, z], dim=-1))).reshape(B * N, D) # [B*11, hidden] with combined context and latent representation
        current_t = last_pos  # [B, 11, 3]
        y_hats = []
        
        for t in range(self.trajectory_len):

            step_in = self.act1(self.pred_embed(current_t)).reshape(B * N, D) # Create embedding for current frame
            hidden_state = self.gru(step_in, hidden_state)                    # Add embedding to the context + hidden representation taking 1 step in time
            hidden_state = self.act1(self.gat_in(hidden_state, edge_values))  # Create GAT for current time step/frame
            y_hat = self.out(hidden_state).view(B, N, -1)                     # [B, 11, 3]
            y_hats.append(y_hat)
            use_teacher = (y is not None) and (random.random() < teacher_forcing_ratio) # Random selects x% of the time to use ground truth labels or actual predictions. 
            current_t = y[:, t] if use_teacher else y_hat
            
        return torch.stack(y_hats, dim=1)                                    # [B, horizon, 11, 3]
        
class CVAE(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=400, latent_dim=256, trajectory_len=20, heads=1, dropout=0.0):

        """
            args:
                input_dim: dim of each entity coordinate (x, y, z = 3)
                hidden_dim: dim of hidden layer
                latent_dim: dim of latents
                trajectory_len: number of future frames to predict (20)
                
        """
        super(CVAE, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.trajectory_len = trajectory_len
        self.heads = heads
        self.dropout = dropout
        self.context_encoder = ContextEncoder(input_dim=self.input_dim, hidden_dim=self.hidden_dim, heads=self.heads, dropout=self.dropout)
        self.posterior_encoder = PosteriorEncoder(input_dim=self.input_dim, hidden_dim=self.hidden_dim, latent_dim=self.latent_dim, heads=self.heads, dropout=self.dropout)
        self.decoder = Decoder(latent_dim=self.latent_dim, hidden_dim=self.hidden_dim, output_dim=self.input_dim, trajectory_len=self.trajectory_len, heads=self.heads, dropout=self.dropout)

    def reparameterize(self, mu, logvar):
        """
            args:
                mu: [B, 11, latent_dim]
                logvar: [B, 11, latent_dim]
            outputs:
                z: reparameterized representation [B, 11, latent_dim]

        """

        z = None
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std) # Random Number with Same Dimension as Std
        z = mu + (std * eps)

        return z
    
    @torch.jit.export
    def encode(self, x, y=None):
        """
            args:
                x: past trajectory [B, T_past, 11, 3]
                y: optional future trajectory [B, T_future, 11, 3]
            outputs:
                z: latent representation [B, 11, latent_dim]
                mu: mean latent [B, 11, latent_dim]
                logvar: log variance latent [B, 11, latent_dim]
        """
        # Encode is called only during training where context encoder is used in both training and inference as the conditional part of the encoder. 
        z, mu, logvar = None, None, None
        full_traj = torch.cat([x, y], dim=1) if y is not None else x
        mu, logvar = self.posterior_encoder(full_traj)
        z = self.reparameterize(mu, logvar)

        return (z, mu, logvar)
    
    def forward(self, x, y=None, teacher_forcing_ratio=0.0):
        """
            args:
                x: past trajectory [B, T_past, 11, 3]
                y: future trajectory [B, T_future, 11, 3]
                teacher_forcing_ratio: probability of feeding ground-truth frame at each step
            outputs:
                out: predicted future trajectory [B, trajectory_len, 11, 3]
                mu: mean latent [B, 11, latent_dim]
                logvar: log variance latent [B, 11, latent_dim]
        """
        
        # When we train the model, we combine the full trajectory of 30 frames (10 past + 20 future) and pass it through the posterior encoder to get the latent representation z.
        # We use the separate posterior encoder to create the learned laten space while context encoder feeds directly into the decoder as the conditional representation.
        out, mu, logvar = None, None, None
        context, last_pos = self.context_encoder(x)
        z, mu, logvar = self.encode(x, y)
        out = self.decoder(context, z, last_pos, y=y, teacher_forcing_ratio=teacher_forcing_ratio)

        return (out, mu, logvar)
        
    @torch.jit.export
    @torch.no_grad()
    def generate(self, x, z=None):
        """
            args:
                x: past trajectory [B, T_past, 11, 3]
                z: optional latent representation [B, 11, latent_dim] (sampled from N(0, I) if None)
            outputs:
                out: predicted future trajectory [B, trajectory_len, 11, 3]
        """
        # Encode is called only during training where context encoder is used in both training and inference as the conditional part of the encoder. 
        out = None
        context, last_pos = self.context_encoder(x)
        if z is None:
            z = torch.randn(x.shape[0], x.shape[2], self.latent_dim, device=x.device)
        out = self.decoder(context, z, last_pos, y=None, teacher_forcing_ratio=0.0)
        return out

class CVAELoss(nn.Module):
    def __init__(self, beta=1, recon_loss='l2', reduction='mean', return_losses=False):
        super(CVAELoss, self).__init__()
        self.beta = beta
        if recon_loss.lower() == 'l2':
            self.reconstruction_loss = nn.MSELoss(reduction=reduction)
        if recon_loss.lower() =='l1':
            self.reconstruction_loss = nn.L1Loss(reduction=reduction)
        self.return_losses = return_losses
        
    def forward(self, reconstructed, original, mu, logvar):
        loss, loss_recon, loss_kl = None, None, None
        loss_recon = self.reconstruction_loss(reconstructed, original)
        loss_kl = (-0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=-1)).mean()
        loss = loss_recon + (self.beta * loss_kl)
        
        if self.return_losses:
            return loss, loss_recon, loss_kl
        else:
            return loss

def get_teacher_forcing_ratio(epoch, total_epochs, start=1.0, end=0.0):
    """Linearly decay teacher forcing ratio from start to end across epochs."""
    progress = min(1.0, epoch / max(1, total_epochs - 1))
    return start + (end - start) * progress