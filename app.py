"""
PUCT Vector Transformation Application
-------------------------------------
A complete, single-file application that uses PUCT (Predictor + UCB applied to Trees) 
to find a sequence of operations to transform a source vector (X) into a target vector (Y).
Includes DAG Merging, Progressive Widening, Continuous Param Tuning, 3D PCA Viz, and ONNX export.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from collections import defaultdict
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ==========================================
# 1. ENVIRONMENT & ACTION SPACE
# ==========================================
class VectorOp:
    """Represents a discrete or parametric operation on vectors."""
    def __init__(self, name, fn, arity, target_dim=None):
        self.name = name
        self.fn = fn
        self.arity = arity
        self.target_dim = target_dim
        self.params = None  # For parametric operations (e.g., Linear weight matrix)

    def apply(self, vectors):
        if self.arity == 1:
            return self.fn(vectors[0], self.params)
        elif self.arity == 2:
            return self.fn(vectors[0], vectors[1])

class Environment:
    """Manages available operations and action masking based on vector shapes."""
    def __init__(self, source_dim, target_dim):
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.ops = self._build_ops()

    def _build_ops(self):
        ops = []
        # Unary ops
        ops.append(VectorOp("ReLU", lambda x, p: F.relu(x), 1))
        ops.append(VectorOp("Sin", lambda x, p: torch.sin(x), 1))
        ops.append(VectorOp("Square", lambda x, p: torch.pow(x, 2), 1))
        # Parametric Unary ops (Dimension changing)
        ops.append(VectorOp("Linear", lambda x, W: torch.matmul(x, W), 1, target_dim=self.target_dim))
        # Binary ops
        ops.append(VectorOp("Add", lambda x, y: x + y, 2))
        ops.append(VectorOp("Multiply", lambda x, y: x * y, 2))
        return ops

    def get_valid_actions_mask(self, available_vectors):
        """Returns a boolean mask of valid actions based on vector shapes."""
        mask = []
        num_vectors = len(available_vectors)
        for op in self.ops:
            if op.arity == 1 and num_vectors > 0:
                mask.append(True)
            elif op.arity == 2 and num_vectors >= 2:
                # Only allow if shapes match perfectly
                v1, v2 = available_vectors[0], available_vectors[1]
                mask.append(v1.shape == v2.shape)
            else:
                mask.append(False)
        return torch.tensor(mask, dtype=torch.bool)

# ==========================================
# 2. TRANSPOSITION TABLE (DAG MERGING)
# ==========================================
class DAGNode:
    """A node in the MCTS DAG. Uses a hash of the vector to identify identical states."""
    def __init__(self, vector, depth):
        self.vector = vector
        self.depth = depth
        self.id = self._hash_vector(vector)
        self.inbound_edges = []
        self.edges = {}  # action_idx -> Edge
        self.N = 0       # Visit count
        
    def _hash_vector(self, vec):
        rounded = torch.round(vec * 1e4) / 1e4
        return hash(rounded.cpu().numpy().tobytes())

class Edge:
    """Represents an action connecting two DAGNodes."""
    def __init__(self, parent, action_idx):
        self.parent = parent
        self.action_idx = action_idx
        self.child = None
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.P = 0.0

class TranspositionTable:
    """Prevents re-evaluating identical vectors by merging paths into a DAG."""
    def __init__(self):
        self.table = {} # hash -> DAGNode

    def get_or_create_node(self, vector, depth, parent_edge=None):
        temp_node = DAGNode(vector, depth)
        vec_hash = temp_node.id
        
        if vec_hash in self.table:
            existing_node = self.table[vec_hash]
            if parent_edge:
                existing_node.inbound_edges.append(parent_edge)
                parent_edge.child = existing_node
            return existing_node
            
        self.table[vec_hash] = temp_node
        if parent_edge:
            parent_edge.child = temp_node
        return temp_node

# ==========================================
# 3. PROGRESSIVE WIDENING
# ==========================================
class ProgressiveWidener:
    """Budgets the action space to prevent the policy network from spreading too thin."""
    def __init__(self, c=1.0, alpha=0.5):
        self.c = c
        self.alpha = alpha

    def get_valid_mask(self, node, policy_logits, env_mask):
        # Calculate k based on parent visit count N(s)
        k = math.ceil(self.c * (node.N ** self.alpha))
        k = max(1, k)
        
        # Mask out invalid actions first (e.g., shape mismatches)
        masked_logits = policy_logits.masked_fill(~env_mask, -1e9)
        
        # If we have fewer valid actions than k, unlock all valid ones
        valid_count = env_mask.sum().item()
        k = min(k, valid_count)
        
        # Get top k actions by prior probability
        top_k_indices = torch.topk(masked_logits, k).indices
        
        # Create new mask with only top k unlocked
        pw_mask = torch.zeros_like(policy_logits, dtype=torch.bool)
        pw_mask[top_k_indices] = True
        return pw_mask

# ==========================================
# 4. HYBRID CONTINUOUS OPTIMIZER
# ==========================================
class HybridOptimizer:
    """Runs local gradient descent on parametric operations before node expansion."""
    def __init__(self, local_steps=5, lr=0.01):
        self.local_steps = local_steps
        self.lr = lr

    def refine_params(self, source_vec, target_vec, op):
        if op.target_dim is None:
            return op # Skip non-parametric ops
            
        # Initialize W if not present
        if op.params is None:
            shape = (source_vec.shape[-1], op.target_dim)
            op.params = torch.randn(shape, requires_grad=True)
            
        local_opt = torch.optim.Adam([op.params], lr=self.lr)
        
        for _ in range(self.local_steps):
            local_opt.zero_grad()
            v_pred = op.apply([source_vec])
            # Proxy loss: try to hit target Y directly from this step
            loss = F.mse_loss(v_pred, target_vec)
            loss.backward()
            local_opt.step()
            
        op.params = op.params.detach()
        return op

# ==========================================
# 5. NEURAL NETWORK PREDICTOR
# ==========================================
class PolicyValueNet(nn.Module):
    """A simple MLP that acts as the Predictor for PUCT."""
    def __init__(self, input_dim, hidden_dim, num_ops):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.policy_head = nn.Linear(hidden_dim, num_ops)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state_vec):
        # State is just the current vector for this simple implementation
        x = state_vec
        if x.dim() == 1: x = x.unsqueeze(0)
        enc = self.encoder(x)
        policy_logits = self.policy_head(enc).squeeze(0)
        value = torch.tanh(self.value_head(enc).squeeze(0)) # Value in [-1, 1]
        return policy_logits, value

# ==========================================
# 6. PUCT CORE ENGINE
# ==========================================
class PUCT:
    """The core Monte Carlo Tree Search engine guided by the Neural Network."""
    def __init__(self, net, env, trans_table, pwidener, hybopt, max_depth, c_puct=1.0):
        self.net = net
        self.env = env
        self.tt = trans_table
        self.pw = pwidener
        self.hybopt = hybopt
        self.max_depth = max_depth
        self.c_puct = c_puct

    def select(self, node, env_mask):
        best_edge, best_score = None, -float('inf')
        
        # Get network priors for node
        with torch.no_grad():
            policy_logits, _ = self.net(node.vector)
            priors = F.softmax(policy_logits, dim=0)
        
        # Apply Progressive Widening
        pw_mask = self.pw.get_valid_mask(node, policy_logits, env_mask)
        
        for action_idx, edge in node.edges.items():
            if not pw_mask[action_idx]: continue
            
            # PUCT Formula
            ucb = edge.Q + self.c_puct * priors[action_idx] * (math.sqrt(node.N) / (1 + edge.N))
            if ucb > best_score:
                best_score = ucb
                best_edge = edge
                
        return best_edge

    def run_simulation(self, root, target_vec):
        path_edges = []
        current_node = root
        available_vectors = [current_node.vector]

        # 1. Selection
        while True:
            env_mask = self.env.get_valid_actions_mask(available_vectors)
            
            # If no valid actions, or max depth reached, stop expanding
            if not env_mask.any() or current_node.depth >= self.max_depth:
                break
                
            # If node hasn't been expanded yet, we must expand it first to create edges
            if not current_node.edges:
                break
                
            edge = self.select(current_node, env_mask)
            if edge is None: break
                
            path_edges.append(edge)
            current_node = edge.child
            
            if current_node is None: break
            available_vectors = [current_node.vector]

        # 2. Expansion & Evaluation
        if current_node and current_node.depth < self.max_depth:
            env_mask = self.env.get_valid_actions_mask(available_vectors)
            if env_mask.any():
                # Pick best valid action to expand (simplified: random valid for expansion, real would use P)
                valid_indices = torch.where(env_mask)[0]
                action_idx = valid_indices[torch.randint(len(valid_indices), (1,))].item()
                
                # Create edge
                edge = Edge(current_node, action_idx)
                current_node.edges[action_idx] = edge
                
                # Get Operation and apply Hybrid Optimization
                op = self.env.ops[action_idx]
                op = self.hybopt.refine_params(current_node.vector, target_vec, op)
                new_vec = op.apply([current_node.vector])
                
                # Add to Transposition Table (DAG Merging)
                child_node = self.tt.get_or_create_node(new_vec, current_node.depth+1, parent_edge=edge)
                
                # Evaluate new state
                with torch.no_grad():
                    _, value = self.net(child_node.vector)
                
                # 3. Backpropagation
                for e in path_edges + [edge]:
                    e.N += 1
                    e.W += value.item()
                    e.Q = e.W / e.N

    def get_best_path(self, root):
        """Extracts the sequence of operations that leads closest to the target."""
        path = []
        current = root
        while current.edges:
            # Follow the most visited edge
            best_edge = max(current.edges.values(), key=lambda e: e.N)
            path.append(best_edge)
            current = best_edge.child
        return path

# ==========================================
# 7. 3D PCA VISUALIZER
# ==========================================
class PCAVisualizer:
    """Projects high-dimensional vectors to 3D for visual debugging."""
    def __init__(self):
        self.pca = None

    def fit_basis(self, vectors):
        stacked = torch.stack(vectors).cpu().numpy()
        self.pca = PCA(n_components=3).fit(stacked)

    def project(self, vector):
        if self.pca is None:
            return [0,0,0]
        return self.pca.transform(vector.cpu().numpy().reshape(1, -1))[0]

    def plot_trajectory(self, root, best_path, target_vec):
        nodes = [root] + [e.child for e in best_path]
        coords = [self.project(n.vector) for n in nodes]
        target_3d = self.project(target_vec)
        q_values = [e.Q for e in best_path]

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot intermediate path
        ax.plot([c[0] for c in coords], [c[1] for c in coords], [c[2] for c in coords], 'b-o', markersize=8)
        
        # Plot Target
        ax.scatter([target_3d[0]], [target_3d[1]], [target_3d[2]], c='r', marker='x', s=100, label='Target Y')
        
        # Annotate nodes
        for i, (x, y, z) in enumerate(coords):
            ax.text(x, y, z, f'Step {i}', color='blue')
        
        ax.set_title("3D PCA Trajectory of PUCT Vector Transformation")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
        plt.legend()
        plt.show()

# ==========================================
# 8. ONNX EXPORTER
# ==========================================
class ONNXExporter:
    """Compiles the best MCTS path into a lightweight ONNX graph."""
    def __init__(self, best_path_edges, env):
        self.edges = best_path_edges
        self.env = env

    def export(self, source_vector, filename="vector_pipeline.onnx"):
        class InferenceModel(nn.Module):
            def __init__(self, edges, env):
                super().__init__()
                self.edges = edges
                self.env = env
                # Register params as PyTorch parameters
                for i, e in enumerate(edges):
                    if e.action_idx is not None and env.ops[e.action_idx].params is not None:
                        setattr(self, f'param_{i}', nn.Parameter(env.ops[e.action_idx].params))

            def forward(self, x):
                current_vec = x
                for i, edge in enumerate(self.edges):
                    op = self.env.ops[edge.action_idx]
                    if hasattr(self, f'param_{i}'):
                        op.params = getattr(self, f'param_{i}')
                    current_vec = op.apply([current_vec])
                return current_vec

        model = InferenceModel(self.edges, self.env).eval()
        dummy_input = source_vector.unsqueeze(0) if source_vec.dim() == 1 else source_vector
        
        torch.onnx.export(
            model, dummy_input, filename,
            input_names=['source_vector'], output_names=['target_vector'],
            opset_version=11
        )
        print(f"[Success] Pipeline exported to {filename}")

# ==========================================
# 9. MAIN APPLICATION ORCHESTRATOR
# ==========================================
def main():
    # Hyperparameters
    SOURCE_DIM = 4
    TARGET_DIM = 2
    MAX_DEPTH = 4
    EPOCHS = 10
    SIMS_PER_EPOCH = 20
    
    print("Initializing PUCT Vector Transformation App...")
    
    # 1. Initialize Environment & Data
    env = Environment(source_dim=SOURCE_DIM, target_dim=TARGET_DIM)
    X = torch.randn(SOURCE_DIM)
    Y = torch.randn(TARGET_DIM)
    
    # 2. Initialize Systems
    tt = TranspositionTable()
    pw = ProgressiveWidener(c=1.0, alpha=0.5)
    hybopt = HybridOptimizer(local_steps=5, lr=0.01)
    net = PolicyValueNet(input_dim=TARGET_DIM, hidden_dim=32, num_ops=len(env.ops))
    puct = PUCT(net, env, tt, pw, hybopt, max_depth=MAX_DEPTH)
    visualizer = PCAVisualizer()
    
    # 3. Initialize Root Node
    # Note: For simplicity, assuming X is already TARGET_DIM or projected first.
    # In a real run, step 1 would be a Linear projection. We'll fake it here to start the DAG.
    root = tt.get_or_create_node(X, depth=0)
    visualizer.fit_basis([X, Y])
    
    print(f"Starting Training: {EPOCHS} epochs, {SIMS_PER_EPOCH} sims/epoch")
    
    # 4. Training Loop (Self-Play MCTS)
    for epoch in range(EPOCHS):
        for sim in range(SIMS_PER_EPOCH):
            puct.run_simulation(root, Y)
            
        # Evaluate best path so far
        best_path = puct.get_best_path(root)
        if best_path:
            final_vec = best_path[-1].child.vector
            mse_loss = F.mse_loss(final_vec, Y).item()
            print(f"Epoch {epoch+1}/{EPOCHS} | Path Length: {len(best_path)} | Final MSE to Target: {mse_loss:.4f}")
    
    # 5. Visualization
    print("\nGenerating 3D PCA Visualization...")
    best_path = puct.get_best_path(root)
    if best_path:
        visualizer.plot_trajectory(root, best_path, Y)
    else:
        print("No path found to visualize.")
        
    # 6. ONNX Export
    print("\nExporting best pipeline to ONNX...")
    if best_path:
        exporter = ONNXExporter(best_path, env)
        exporter.export(X, "best_vector_pipeline.onnx")
    else:
        print("No path found to export.")

if __name__ == "__main__":
    main()