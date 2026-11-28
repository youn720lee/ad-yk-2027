"""Evaluate a PEFT adapter with the user's completed, unchanged full-MMAD baseline evaluator."""
import argparse
from contextlib import closing
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sqlite3


BASE_RUN = "runs/mmad-full-qwen3vl8b-1shot-v1"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_settings(db_path, evaluator):
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT value FROM settings").fetchall()
        counts = db.execute("SELECT COUNT(*), COUNT(DISTINCT image) FROM answers").fetchone()
    if len(rows) != 1 or counts != (39670, 8366):
        raise SystemExit(f"Expected the completed 39,670-question base run: {db_path} ({counts})")
    config = json.loads(rows[0][0])
    if config.get("runner_sha256") != file_hash(evaluator):
        raise SystemExit("Evaluator SHA-256 differs from the source used for the base run.")
    return config


def adapter_files(path):
    config = path / "adapter_config.json"
    if not config.is_file():
        raise SystemExit(f"Missing adapter_config.json in {path}")
    weights = sorted(p for p in path.glob("adapter_model*")
                     if p.is_file() and p.suffix in {".safetensors", ".bin", ".json"})
    if not any(p.suffix in {".safetensors", ".bin"} for p in weights):
        raise SystemExit(f"Missing PEFT weights in {path}")
    return {p.name: file_hash(p) for p in [config, *weights]}


def patched_evaluator(source):
    # Only redirect outputs, extend the saved run identity, and attach the adapter.
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    matches = {key: 0 for key in ("run", "settings", "model")}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in matches:
            continue
        name, value = target.id, node.value
        if name == "run":
            if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id == "Path" and len(value.args) == 1
                    and isinstance(value.args[0], ast.Constant) and value.args[0].value == BASE_RUN):
                raise SystemExit("Unrecognized evaluator output directory configuration.")
            node.value = ast.Name(id="_adapter_output", ctx=ast.Load())
        else:
            if name == "settings":
                if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                        and isinstance(value.func.value, ast.Name) and value.func.value.id == "json"
                        and value.func.attr == "dumps"):
                    raise SystemExit("Unrecognized evaluator settings assignment.")
                helper = "_adapter_run_settings"
            else:
                direct_load = isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                load = value.func.value if direct_load and value.func.attr == "eval" else None
                if not (isinstance(load, ast.Call) and isinstance(load.func, ast.Attribute)
                        and load.func.attr == "from_pretrained"
                        and isinstance(load.func.value, ast.Name)
                        and load.func.value.id == "Qwen3VLForConditionalGeneration"):
                    raise SystemExit("Unrecognized baseline model loader.")
                helper = "_attach_adapter"
            node.value = ast.Call(func=ast.Name(id=helper, ctx=ast.Load()), args=[value], keywords=[])
        matches[name] += 1
    if matches != {"run": 1, "settings": 1, "model": 1}:
        raise SystemExit(f"Unexpected evaluator structure: {matches}")
    return compile(ast.fix_missing_locations(tree), str(source), "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, default=Path("scripts/mmad/evaluate_full_qwen.py"))
    parser.add_argument("--baseline-db", type=Path, default=Path(BASE_RUN) / "answers.sqlite")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    src = args.evaluator.resolve(strict=True)
    baseline_db = args.baseline_db.resolve(strict=True)
    adapter = args.adapter.resolve(strict=True)
    out = args.out.resolve()
    if out == baseline_db.parent or out.is_relative_to(baseline_db.parent):
        raise SystemExit("Use an output directory outside the completed base run.")
    expected = baseline_settings(baseline_db, src)
    files = adapter_files(adapter)
    revision = {
        "adapter_files_sha256": files,
        "adapter_path": str(adapter),
        "evaluation_wrapper_sha256": file_hash(Path(__file__)),
        "peft_version": importlib.metadata.version("peft"),
    }
    code = patched_evaluator(src)

    def run_settings(original):
        config = json.loads(original)
        if config != expected:
            changes = sorted(k for k in config.keys() | expected.keys() if config.get(k) != expected.get(k))
            raise SystemExit("Base and adapter evaluation settings differ: " + ", ".join(changes))
        config.update(revision)
        return json.dumps(config, sort_keys=True)

    def attach(base_model):
        from peft import PeftModel
        return PeftModel.from_pretrained(base_model, str(adapter), is_trainable=False).eval()

    print(f"Baseline evaluator SHA-256: {expected['runner_sha256']}", flush=True)
    print(f"Adapter: {adapter}\nOutput: {out}", flush=True)
    if args.check_only:
        return
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".adapter-evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Evaluation already running in {out}")
        exec(code, {
            "__name__": "__main__", "__file__": str(src),
            "_adapter_output": out, "_adapter_run_settings": run_settings,
            "_attach_adapter": attach,
        })


if __name__ == "__main__":
    main()
