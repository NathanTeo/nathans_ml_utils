# ========================================
# Imports

import csv
from pathlib import Path
from typing import Any

from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities import rank_zero_only

# ========================================
# Loggers


class ResumableCSVLogger(Logger):
    ### All test metrics must be logged with prefix "test" (!!!)
    def __init__(
        self,
        save_dir: str | Path,
    ):
        self._save_dir = Path(save_dir)
        self._save_dir.mkdir(parents=True, exist_ok=True)

        self._train_val_path: Path = self._save_dir / "metrics.csv"
        self._test_path: Path = self._save_dir / "test_metrics.csv"

        # Keyed by (epoch, step)
        self._train_val_rows: dict[tuple[str, str], dict[str, Any]] = {}
        self._test_rows: dict[tuple[str, str], dict[str, Any]] = {}

        self._load_existing(self._train_val_path, self._train_val_rows)
        self._load_existing(self._test_path, self._test_rows)

    @property
    def name(self) -> str:
        return "resumable_csv"

    @property
    def version(self) -> str:
        return "0"

    @property
    def save_dir(self) -> str:
        return str(self._save_dir)

    @property
    def log_dir(self) -> str:
        return str(self._save_dir)

    @staticmethod
    def _load_existing(
        path: Path,
        rows: dict[tuple[str, str], dict[str, Any]],
    ) -> None:
        if not path.exists():
            return

        with path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                key = (row.get("epoch", ""), row.get("step", ""))
                rows[key] = row  # Update mutable object --> rows do not need to be returned

    @staticmethod
    def _to_scalar(value: Any) -> Any:
        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, RuntimeError):
                pass
        return value

    @staticmethod
    def _write_csv(
        path: Path,
        rows: dict[tuple[str, str], dict[str, Any]],
    ) -> None:
        if not rows:
            return

        # Collect columns dynamically.
        columns: list[str] = ["epoch", "step"]
        for row in rows.values():
            for key in row:
                if key not in columns:
                    columns.append(key)

        # Sort chronologically by epoch, then step.
        sorted_rows = sorted(
            rows.values(),
            key=lambda row: (
                int(row.get("epoch") or -1),
                int(row.get("step") or -1),
            ),
        )

        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=columns,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(sorted_rows)

    @rank_zero_only
    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
    ) -> None:
        metrics = {key: self._to_scalar(value) for key, value in metrics.items()}

        # Get epoch and step
        epoch = metrics.pop("epoch", "")
        step = step if step is not None else metrics.pop("step", "")

        epoch = str(epoch)
        step = str(step)

        key = (epoch, step)

        # Route test metrics separately based on their prefix. This is to prevent accidentally overwriting train metrics
        is_test: bool = any(metric.startswith("test/") for metric in metrics)

        rows: dict = self._test_rows if is_test else self._train_val_rows
        path: Path = self._test_path if is_test else self._train_val_path

        # Create row if it doesn't exist; otherwise update it.
        if key not in rows:
            rows[key] = {"epoch": epoch, "step": step}

        rows[key].update(metrics)  # Update adds metrics to inner dict

        self._write_csv(path, rows)

    @rank_zero_only
    def log_hyperparams(self, params: Any) -> None:
        # Optional: save hyperparameters separately if desired.
        pass

    @rank_zero_only
    def save(self) -> None:
        self._write_csv(self._train_val_path, self._train_val_rows)
        self._write_csv(self._test_path, self._test_rows)

    @rank_zero_only
    def finalize(self, status: str) -> None:
        self.save()
