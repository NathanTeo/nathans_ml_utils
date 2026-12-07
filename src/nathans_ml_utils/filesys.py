# ========================================
# Imports
import shutil
from pathlib import Path
from typing import Optional

# ========================================
# Functions


def mkdirs(paths: list[Path] | list[str]) -> None:
    """Create directories if they do not exist.

    Args:
        paths: list of paths to create.
    """
    # Ensure path type
    paths = [Path(path) for path in paths]

    # Create dirs
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def clr_paths(paths: list[Path] | list[str]) -> None:
    """Deletes all directories or files in list

    Args:
        paths: list of paths to delete
    """
    # Ensure path type
    paths = [Path(path) for path in paths]

    # Delete file/dir
    for path in paths:
        if path.exists():
            (path.unlink() if path.is_file() else shutil.rmtree(path))


def reset_dirs(paths: list[Path] | list[str]) -> None:
    """Clears all directories or files from directories in list

    Args:
        paths: list of paths to reset
    """
    # Delete
    clr_paths(paths)

    # Remake
    mkdirs(paths)


def sync_dirs(src: Path, dst: Path):
    """Sync all directory contents between src and dst.

    Args:
        src: Source path.
        dst: Destination path.
    """
    # Enforcing pathlib
    src = Path(src)
    dst = Path(dst)

    # Ensure destination exists
    dst.mkdir(parents=True, exist_ok=True)

    # Copy/update all files and directories from src to dst
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            sync_dirs(item, target)  # recursive
        else:
            shutil.copy2(item, target)

    # Delete files and dirs in dst that don't exist in src
    for item in list(dst.iterdir()):
        if not (src / item.name).exists():
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()


def init_run(
    name: str,
    dir: str | Path,
    example_run: Optional[str] = "toy_example",
    verbose: bool = False,
) -> None:
    """Initializes standard file structure for a new model run.
    Creates folders and config file

    Args:
        name: Name of specific run.
        dir: Path where model runs are located.
        example_run: Run to pull config file from if available.
    """
    dst_dir = Path(dir)
    run_dir: Path = dst_dir / name

    # Create directories
    result_dir: Path = run_dir / "results"
    log_dir: Path = run_dir / "logs"
    ckpt_dir: Path = run_dir / "checkpoints"
    backup_dir: Path = run_dir / "backup"
    mkdirs(
        [
            result_dir,
            log_dir,
            log_dir / "plots",
            ckpt_dir,
            backup_dir / "logs",
            backup_dir / "checkpoints",
        ]
    )
    if verbose:
        print(f"[INFO] Folders created for run {name}")

    # Create config file
    if (
        any(example_run in path.name for path in dst_dir.iterdir())
    ):  # Copy from example if available
        shutil.copy(dst_dir / example_run / "config.yaml", run_dir)
        if verbose:
            print(f"[INFO] Config file copied from {example_run}")
    else:
        (run_dir / "config.yaml").touch()
        if verbose:
            print("[INFO] Blank config file created")
