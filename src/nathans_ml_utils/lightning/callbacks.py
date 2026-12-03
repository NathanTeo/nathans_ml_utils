# ========================================
# Imports
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

import lightning as L
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from lightning.pytorch.callbacks import TQDMProgressBar
from pandas import DataFrame

import nathans_ml_utils.filesys as filesys

# ========================================
# Configured callbacks

# DRAC progress bar configuration
drac_progress_bar = TQDMProgressBar(refresh_rate=20, leave=False)


# ========================================
# Callbacks


class BackupCallback(pl.Callback):
    """Callback to backup checkpoints and logs every n epochs."""

    def __init__(self, backup_dir: Path | str, n_epochs: int = 5) -> None:
        self.n_epochs = n_epochs
        self.backup_dir = Path(backup_dir)
        filesys.mkdirs([self.backup_dir / "checkpoints", self.backup_dir / "logs"])

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        # Backup every n_epochs
        if (trainer.current_epoch + 1) % self.n_epochs == 0:
            """Create backup of checkpoints and logs"""
            filesys.sync_dirs(
                f"{pl_module.config.run_path}/checkpoints",
                f"{pl_module.config.run_path}/backup/checkpoints",
            )
            filesys.sync_dirs(
                f"{pl_module.config.run_path}/logs",
                f"{pl_module.config.run_path}/backup/logs",
            )
            print("\ncheckpoints and logs backed up")


class ResourceLogger(pl.Callback):
    """Callback to log certain training resource stats"""

    def __init__(self, log_interval: int = 1, sync_cuda: bool = False):
        # Parameters
        self.cuda: bool = torch.cuda.is_available()
        self.log_interval: int = log_interval
        self.sync_cuda: bool = sync_cuda
        self.step_start_time: float = 0.0

    def _start_timer(self, device: torch.device) -> None:
        if self.cuda:
            if self.sync_cuda:
                torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.step_start_time = time.perf_counter()

    def _collect_metrics(self, device: torch.device, prefix: str) -> dict[str, float]:
        if self.cuda and self.sync_cuda:
            torch.cuda.synchronize(device)

        time_elapsed: float = time.perf_counter() - self.step_start_time
        metrics: dict[str, float] = {f"{prefix}/batch_time_s": time_elapsed}

        if self.cuda:
            peak_mem: float = torch.cuda.max_memory_allocated(device) / (1024**3)
            metrics[f"{prefix}/vram_gb"] = peak_mem

        return metrics

    # -------- Train --------
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx % self.log_interval == 0:
            self._start_timer(pl_module.device)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % self.log_interval != 0:
            return

        metrics = self._collect_metrics(pl_module.device, prefix="train")
        pl_module.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            rank_zero_only=True,
        )

    # -------- Test --------
    def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self._start_timer(pl_module.device)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        metrics = self._collect_metrics(pl_module.device, prefix="test")
        pl_module.log(
            "test/total_batch_time_s",
            metrics["test/batch_time_s"],
            on_step=False,
            on_epoch=True,
            reduce_fx="sum",
            rank_zero_only=True,
        )
        if "test/vram_gb" in metrics:
            pl_module.log(
                "test/peak_vram_gb",
                metrics["test/vram_gb"],
                on_step=False,
                on_epoch=True,
                reduce_fx="max",
                rank_zero_only=True,
            )


class SanitizeCheckpointCallback(pl.Callback):
    """
    Lightning callback to automatically convert dict_keys, dict_values, and dict_items
    into lists before saving checkpoints, avoiding pickling errors.
    """

    def _sanitize(self, obj) -> Any:
        """Recursively sanitize objects to make them pickleable."""
        dict_values_type = type({}.values())
        dict_keys_type = type({}.keys())
        dict_items_type = type({}.items())

        if isinstance(obj, dict):
            return {self._sanitize(k): self._sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, (dict_values_type, dict_keys_type, dict_items_type)):
            return list(obj)
        elif isinstance(obj, (list, tuple, set)):
            # Recursively sanitize container elements
            return type(obj)(self._sanitize(x) for x in obj)
        else:
            return obj

    def on_save_checkpoint(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict
    ) -> dict:
        """Hook called automatically before saving a checkpoint."""
        for attr_name in dir(pl_module):
            if attr_name.startswith("_"):
                continue
            # Skip read-only / internal attributes
            if hasattr(type(pl_module), attr_name) and isinstance(
                getattr(type(pl_module), attr_name), property
            ):
                continue

            attr_value = getattr(pl_module, attr_name)
            sanitized = self._sanitize(attr_value)

            setattr(pl_module, attr_name, sanitized)

        return checkpoint


class TrainingSummaryCallback(L.Callback):
    """
    Callback to print summary statistics, and plot metrics.
    Designed to work with ResourceLogger.
    """
    def __init__(
        self,
        output_dir: Path | str,
        metrics_path: Optional[Path | str] = None,
    ):
        super().__init__()

        self.output_dir = Path(output_dir)
        self.metrics_path: Path | None = Path(metrics_path) if metrics_path else None

    def on_fit_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Resolve metrics path
        metrics_path = self.metrics_path

        if metrics_path is None:
            metrics_path = Path(trainer.logger.log_dir) / "metrics.csv"

        if not metrics_path.exists():
            return

        df: DataFrame = pd.read_csv(metrics_path)

        self.save_training_summary(df, pl_module)
        self.plot_logged_data(df)

    def save_training_summary(
        self,
        df: pd.DataFrame,
        pl_module: L.LightningModule,
    ) -> None:
        """Save yaml of training summary statistics."""

        def get_stat(df, col, func):
            if col not in df.columns:
                return None

            return func(df[col].to_numpy())

        summary: dict = {
            "steps": get_stat(df, "step", np.nanmax),
            "epochs": get_stat(df, "epoch", np.nanmax),
            "total_training_time": get_stat(
                df,
                "step_time_s",
                lambda x: str(timedelta(seconds=np.nansum(x))),
            ),
            "mean_step_time_s": get_stat(df, "step_time_s", np.nanmean),
            "min_loss": get_stat(df, "train_loss", np.nanmin),
            "peak_vram_gb": get_stat(df, "step_vram_gb", np.nanmax),
        }

        summary: dict = {k: v for k, v in summary.items() if v is not None}

        summary["learnable_params"] = sum(
            p.numel() for p in pl_module.parameters() if p.requires_grad
        )

        with (self.output_dir / "training_summary_stats.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(summary, f, sort_keys=False)

    def plot_logged_data(self, df: pd.DataFrame) -> None:
        """Plot all logged metrics."""

        columns = df.columns[~df.columns.isin(["epoch", "step"])]
        n_plots = len(columns)

        if n_plots == 0:
            return

        fig, axs = plt.subplots(
            n_plots,
            1,
            figsize=(5, 3 * n_plots),
            squeeze=False,
        )

        for ax, column in zip(axs.flat, columns):
            ax.plot(df["step"], df[column])  # mpl will skip nan entries automatically
            ax.set_xlabel("Step")
            ax.set_ylabel(column)
            ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(self.output_dir / "logged_metrics.png")
        plt.close()
