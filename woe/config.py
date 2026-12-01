"""Command-line conventions and configuration logging shared by the scripts.

Every script parses its arguments with a parser built on `add_common_args`, derives its output directory with
`stage_dir`, writes `config.json` there with `dump_config` (all arguments, the git commit, whether the tree was dirty, the
package versions and the time) and its log with `log_to`. A run can then be reproduced from its output directory alone.
`check` is the logged expected-against-actual check that the scripts and the library modules alike stop on.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import subprocess
import sys
import time
from pathlib import Path

from woe.artifacts import read_json, write_json
from woe.models import MODEL_IDS, spec_for

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACT_ROOT = os.environ.get("WOE_ARTIFACT_ROOT", str(REPO_ROOT / "artifacts"))


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """--help with every fixed default appended as "(default: X)". An option without one (None, or a switch) is left as it is,
    and so is an option whose help states its default itself, as "(default: ...)", because it is computed or reads better."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.default is None or isinstance(action.default, bool) or "(default:" in (action.help or ""):
            return action.help
        return super()._get_help_string(action)


def add_common_args(parser: argparse.ArgumentParser, model: bool = True, random_state_help: str | None = None) -> argparse.ArgumentParser:
    """The options several steps share: --model (required, for a step that takes the model; the others derive it from their
    inputs), --run_name and, for a step with randomness of its own (steps 3 and 4), --random_state with `random_state_help` as its help text.
    Also gives the parser the common --help format (HelpFormatter). Outputs go under $WOE_ARTIFACT_ROOT (default: artifacts/
    in the repository)."""
    parser.formatter_class = HelpFormatter
    if model:
        parser.add_argument("--model", required=True, choices=MODEL_IDS, help="target MoE model, as its Hugging Face id")
    else:
        parser.set_defaults(model=None)
    parser.add_argument("--run_name", default=None, help="name of this run's folder; built from the options when omitted")
    if random_state_help:
        parser.add_argument("--random_state", type=int, default=0, help=random_state_help)
    parser.set_defaults(artifact_root=DEFAULT_ARTIFACT_ROOT)
    return parser


LOG_FORMAT, LOG_DATES = "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
_early_lines: logging.handlers.MemoryHandler | None = None
_log_file: logging.FileHandler | None = None


def setup_logging() -> None:
    """Progress lines to the terminal; they are also kept until `log_to` names the run's folder."""
    global _early_lines
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATES, force=True)
    _early_lines = logging.handlers.MemoryHandler(capacity=1_000_000, flushLevel=logging.CRITICAL + 1)
    logging.getLogger().addHandler(_early_lines)


def log_to(run_dir: Path) -> None:
    """Writes the run's log to <run_dir>/log.txt, the lines logged before included, so every output folder holds the log of
    the run that wrote it; a later call moves the log to another folder (step 3, one adapter per δ)."""
    global _early_lines, _log_file
    root = logging.getLogger()
    if _log_file is not None:
        root.removeHandler(_log_file)
        _log_file.close()
    _log_file = logging.FileHandler(Path(run_dir) / "log.txt", mode="w")
    _log_file.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATES))
    if _early_lines is not None:
        _early_lines.setTarget(_log_file)
        _early_lines.flush()
        root.removeHandler(_early_lines)
        _early_lines = None
    root.addHandler(_log_file)


def stage_dir(args: argparse.Namespace, stage: str, run_name: str) -> Path:
    """<artifact_root>/<stage>/<model short name>/<run_name>, created; `stage` is the writing script's name (e.g. 1_profile).
    A folder that already holds a run is reused only for the same arguments (a rerun, or a crashed run started again):
    `refuse_other_run` stops a run with other arguments before it writes anything."""
    path = Path(args.artifact_root) / stage / spec_for(args.model).short_name / run_name
    refuse_other_run(path, args)
    path.mkdir(parents=True, exist_ok=True)
    return path


NOT_COMPARED = {"artifact_root"}  # where a run is written, not how it was made


def _as_paths(value):
    """A recorded argument with every existing path resolved, so that a relative and an absolute spelling compare equal."""
    if isinstance(value, list):
        return [_as_paths(item) for item in value]
    if isinstance(value, str) and value and Path(value).exists():
        return str(Path(value).resolve())
    return value


def refuse_other_run(path: Path, args: argparse.Namespace) -> None:
    """Stops (SystemExit) when `path` holds a run whose recorded arguments (its config.json) differ from `args`, so that a
    rerun with another payload, δ, decoding or any other setting never mixes its outputs with the earlier run's files.
    Only arguments set on both sides are compared (a value the step fills in after this call is None here)."""
    previous = path / "config.json"
    if not previous.exists():
        return
    old = json.loads(previous.read_text()).get("args", {})
    new = json.loads(json.dumps(vars(args), default=str))
    differ = sorted(key for key in set(old) & set(new) - NOT_COMPARED
                    if new[key] is not None and _as_paths(old[key]) != _as_paths(new[key]))
    if differ:
        shown = "; ".join(f"{key}: {old[key]!r} -> {new[key]!r}" for key in differ[:6])
        raise SystemExit(f"{path} holds a run with other arguments ({shown}); choose another --run_name, or delete the "
                         "folder to run these arguments there")


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "peft", "datasets"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


def dump_config(args: argparse.Namespace, run_dir: Path, extra: dict | None = None) -> None:
    """Writes config.json into run_dir."""
    record = {
        "args": vars(args),
        "argv": sys.argv,
        "git": git_info(),
        "versions": versions(),
        "hostname": os.uname().nodename,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        record.update(extra)
    write_json(Path(run_dir) / "config.json", record)
    logging.info("config written to %s", Path(run_dir) / "config.json")


def load_config(run_dir: Path) -> dict:
    return read_json(Path(run_dir) / "config.json")


def check(condition: bool, message: str) -> None:
    """Logs an expected-against-actual check and stops at the first failure."""
    if not condition:
        logging.error("CHECK FAILED: %s", message)
        raise SystemExit(f"check failed: {message}")
    logging.info("check ok: %s", message)
