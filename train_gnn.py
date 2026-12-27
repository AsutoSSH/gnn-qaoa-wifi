import os
import random

import numpy as np
import torch
import matplotlib.pyplot as plt
import csv

from tqdm.auto import tqdm

from torch.utils.data import DataLoader

from environments.wireless_network import WirelessNetworkEnv
from solvers.gnn import MaxCutGNN, graph_to_data, maxcut_loss, GraphData

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N_TRAIN, N_VAL = 2000, 200
MIN_NODES, MAX_NODES = 10, 25
BATCH_SIZE, EPOCHS, LR = 32, 100, 1e-3
HIDDEN_CHANNELS, NUM_LAYERS = 64, 4

# Toggleable logging & visualization options
LOG_CSV = True
LIVE_PLOT = True
CSV_PATH = "checkpoints/metrics.csv"
PLOT_PATH = "checkpoints/training_curve.png"

class TrainingMonitor:
    def __init__(self, csv_path: str, plot_path: str, log_csv: bool, live_plot: bool):
        self.csv_path = csv_path
        self.plot_path = plot_path
        self.log_csv = log_csv
        self.live_plot = live_plot
        self.epochs, self.train_hist, self.val_hist, self.lrs = [], [], [], []
        self.fig = self.ax = self.train_line = self.val_line = None

        if self.log_csv:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr"])

        if self.live_plot:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 5))
            (self.train_line,) = self.ax.plot([], [], label="Training")
            (self.val_line,) = self.ax.plot([], [], label="Validation")
            self.ax.set_xlabel("Epoch")
            self.ax.set_ylabel("Negative expected cut fraction")
            self.ax.set_title("GNN Training")
            self.ax.legend()
            self.ax.grid(alpha=0.3)
            self.fig.tight_layout()

    def update(self, epoch: int, train_loss: float, val_loss: float, lr: float) -> None:
        self.epochs.append(epoch)
        self.train_hist.append(train_loss)
        self.val_hist.append(val_loss)
        self.lrs.append(lr)

        if self.log_csv:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}", f"{lr:.6e}"])

        if self.live_plot:
            self.train_line.set_data(self.epochs, self.train_hist)
            self.val_line.set_data(self.epochs, self.val_hist)
            self.ax.relim()
            self.ax.autoscale_view()
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.01)

    def close(self, show_final: bool = True) -> None:
        if self.live_plot and self.fig is not None:
            self.fig.savefig(self.plot_path, dpi=150)
            if show_final:
                plt.ioff()
                plt.show()
            else:
                plt.close(self.fig)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def collate_graph_data(batch_list: list[GraphData]) -> GraphData:
    if not batch_list:
        raise ValueError("Cannot collate an empty batch of GraphData.")

    xs, edge_indices, edge_weights, batches = [], [], [], []
    offset = 0

    for graph_idx, g in enumerate(batch_list):
        n = g.num_nodes
        xs.append(g.x)
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index + offset)
            edge_weights.append(g.edge_weight)
        batches.append(torch.full((n,), graph_idx, dtype=torch.long))
        offset += n

    return GraphData(
        x=torch.cat(xs, dim=0),
        edge_index=(
            torch.cat(edge_indices, dim=1)
            if edge_indices
            else torch.empty((2, 0), dtype=torch.long)
        ),
        edge_weight=(
            torch.cat(edge_weights, dim=0)
            if edge_weights
            else torch.empty((0,), dtype=torch.float32)
        ),
        num_nodes=offset,
        batch=torch.cat(batches, dim=0),
        num_graphs=len(batch_list),
    )

def generate_dataset(n_graphs: int, min_nodes: int, max_nodes: int, seed: int) -> list[GraphData]:
    rng = np.random.default_rng(seed)
    dataset = []

    for _ in tqdm(range(n_graphs), desc="Generating graphs"):
        n = int(rng.integers(min_nodes, max_nodes + 1))
        env = WirelessNetworkEnv(
            n_transmitters=n,
            area_size=100,
            interference_radius=40,
            path_loss_exponent=2,
            power_range=(1.0, 2.0),
            seed=int(rng.integers(0, 2**31)),
        )
        if env.graph.number_of_edges() > 0:
            dataset.append(graph_to_data(env.graph, seed=int(rng.integers(0, 2**31))))

    return dataset


def run_epoch(model, loader, optimizer=None) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_graphs = 0

    iterator = tqdm(loader, desc="Training" if is_train else "Validation", leave=False)
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for batch in iterator:
            batch = batch.to(DEVICE)
            if is_train:
                batch.x[:, 2:] = torch.randn_like(batch.x[:, 2:])
                optimizer.zero_grad()

            loss = maxcut_loss(model(batch), batch)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                iterator.set_postfix(loss=f"{loss.item():.5f}", cut_fraction=f"{-loss.item():.4f}")

            n_graphs = getattr(batch, "num_graphs", int(batch.batch.max().item()) + 1)
            total_loss += loss.item() * n_graphs
            total_graphs += n_graphs

    return total_loss / max(total_graphs, 1)


def main() -> None:
    set_seed(SEED)
    print(f"Using device: {DEVICE}")
    os.makedirs("checkpoints", exist_ok=True)

    train_loader = DataLoader(
        generate_dataset(N_TRAIN, MIN_NODES, MAX_NODES, seed=42),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_graph_data,
    )
    val_loader = DataLoader(
        generate_dataset(N_VAL, MIN_NODES, MAX_NODES, seed=10042),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_graph_data,
    )

    model = MaxCutGNN(in_channels=10, hidden_channels=HIDDEN_CHANNELS, num_layers=NUM_LAYERS).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    monitor = TrainingMonitor(CSV_PATH, PLOT_PATH, log_csv=LOG_CSV, live_plot=LIVE_PLOT)

    best_val_loss = float("inf")
    print("Starting Epoch")

    try:
        for epoch in range(1, EPOCHS + 1):
            train_loss = run_epoch(model, train_loader, optimizer=optimizer)
            val_loss = run_epoch(model, val_loader)
            scheduler.step(val_loss)

            lr = optimizer.param_groups[0]["lr"]
            monitor.update(epoch, train_loss, val_loss, lr)
            print(f"Epoch {epoch:03d}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | LR: {lr:.2e}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": {
                            "in_channels": 10,
                            "hidden_channels": HIDDEN_CHANNELS,
                            "num_layers": NUM_LAYERS,
                        },
                        "epoch": epoch,
                        "val_loss": val_loss,
                    },
                    "checkpoints/best_gnn.pt",
                )
                print("Saved best model.")
    finally:
        if not LIVE_PLOT and monitor.epochs:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(monitor.epochs, monitor.train_hist, label="Training")
            ax.plot(monitor.epochs, monitor.val_hist, label="Validation")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Negative expected cut fraction")
            ax.set_title("GNN Training")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(PLOT_PATH, dpi=150)
            plt.close(fig)
        monitor.close(show_final=False)


if __name__ == "__main__":
    main()