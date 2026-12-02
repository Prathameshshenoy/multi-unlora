"""Bounded engine training/validation jobs, separate from legacy Unsloth image.

Stage reservations enforce the user's explicitly authorized task budget. No warm GPU deployments.
Use scripts/run_engine.py to run one stage and retain the returned app ID.
"""
import modal

import config

app = modal.App("multi-unlora-engine")
volume = modal.Volume.from_name("multi-unlora-vol")
base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.6", "peft==0.18.1", "accelerate==1.13.0",
                 "datasets==4.3.0", "huggingface-hub==0.36.0",
                 "fastapi>=0.115,<1", "httpx>=0.27,<1", "uvicorn>=0.30,<1")
    .env({"HF_HOME": "/vol/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
)


def with_engine_sources(image):
    # Runtime source mounts must be the final image operation.
    return (image.add_local_python_source("config", "inference", "repe", "evaluation", "training", "demo", "hardware")
            .add_local_dir("web", remote_path="/root/web"))


engine_image = with_engine_sources(base_image)


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, timeout=900,
              max_containers=1, retries=0, cpu=1, memory=4096, scaledown_window=2)
def prepare_demo_runtime(manifest_path=None):
    """Build the model image and validate an installed bundle without a GPU."""
    from inference.runtime import validate_artifacts, artifact_paths
    path = manifest_path or '/vol/runs/demo_v1/manifest.json'
    manifest = validate_artifacts(path)
    if not artifact_paths(path)['repe'].is_file():
        raise RuntimeError('Installed model is missing its calibration vectors')
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=manifest['base_model'], revision=manifest['model_revision'],
                      allow_patterns=['*.json', '*.safetensors', 'tokenizer.model', '*.tiktoken'])
    volume.commit()
    return {'ready':True, 'model_revision':manifest['model_revision']}


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, timeout=600,
              max_containers=1, retries=0, cpu=1, memory=4096, scaledown_window=2)
def preflight():
    from huggingface_hub import HfApi
    from datasets import load_dataset
    from pathlib import Path
    import torch
    import transformers
    import peft
    info = HfApi().model_info(config.BASE_MODEL_NAME)
    result = {"model": config.BASE_MODEL_NAME, "model_revision": info.sha,
              "torch": str(torch.__version__), "transformers": transformers.__version__,
              "peft": peft.__version__, "artifacts": [p.name for p in Path('/vol').iterdir()]}
    for name, subset, split in (("pminervini/HaluEval", "qa", "data"),
                                ("LLM-LAT/harmful-dataset", None, "train")):
        ds = load_dataset(name, subset, split=split)
        result[name] = {"rows": len(ds), "columns": ds.column_names}
    volume.commit()
    return result


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=3600, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def train_pilot(steps: int = 80):
    import json
    from training.pilot import run_pilot
    try:
        result = run_pilot(steps=steps)
        return json.loads(json.dumps(result))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1200, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_pilot():
    import json
    from evaluation.quality import evaluate_pilot as evaluate
    try:
        return json.loads(json.dumps(evaluate()))
    finally:
        volume.commit()


def serve_gpu_app():
    """Factory registered only for an explicitly budgeted local session."""
    import os
    if not os.environ.get('MULTI_UNLORA_API_TOKEN'):
        raise RuntimeError('A session access token is required')
    from demo.app import create_app
    from demo.backends import GPUBackend
    backend = GPUBackend()
    if os.environ.get('MULTI_UNLORA_SPECIFICITY_DIAGNOSTIC')=='1':
        import json
        from pathlib import Path
        backend._load()
        from inference.operator import OPERATOR_VERSION
        backend.operator_version = OPERATOR_VERSION
        target = Path(config.RESULTS_DIR)/'paired_specificity.json'
        if not target.exists():
            try:
                from evaluation.specificity import run_specificity
                run_specificity(backend.model,backend.tokenizer,n=8)
            except Exception as exc:
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_text(json.dumps({'status':'failed','error_type':type(exc).__name__,
                    'quality_improvement_verified':False}))
            volume.commit()
    return create_app(backend)


def register_local_demo(token, deadline, *, diagnose=False, manifest_path=None):
    """Ephemeral authenticated GPU endpoint; expires with the local session."""
    if manifest_path is not None and diagnose:
        raise ValueError('The legacy specificity diagnostic supports canonical artifacts only')
    runtime_environment = {'MULTI_UNLORA_BACKEND':'gpu',
        'MULTI_UNLORA_DEMO_DEADLINE':str(deadline),
        'MULTI_UNLORA_SPECIFICITY_DIAGNOSTIC':'1' if diagnose else '0'}
    if manifest_path is not None:
        runtime_environment['MULTI_UNLORA_MANIFEST'] = str(manifest_path)
    image = with_engine_sources(base_image.env(runtime_environment))
    factory = modal.concurrent(max_inputs=8)(modal.asgi_app()(serve_gpu_app))
    return app.function(name='local_gpu_api',image=image,
        volumes={config.VOLUME_MOUNT:volume},gpu='A100-40GB',timeout=300,
        max_containers=1,cpu=2,memory=16384,scaledown_window=60,
        secrets=[modal.Secret.from_dict({'MULTI_UNLORA_API_TOKEN':token})])(factory)


_local_rpc_backend = None
_local_rpc_diagnosed = False


def local_model_rpc_generate(prompt, max_new_tokens, sentence_limit):
    # Module-based functions support a Python 3.11 GPU image even when the
    # local launcher runs Python 3.14; no client bytecode/model is pickled.
    import os
    import threading
    import time
    from demo.backends import GPUBackend
    global _local_rpc_backend, _local_rpc_diagnosed
    deadline = float(os.environ['MULTI_UNLORA_DEMO_DEADLINE'])
    if time.time() >= deadline:
        yield 'error', {'message':'This local session has expired.'}
        return
    yield 'rpc_started', {'call_id':modal.current_function_call_id()}
    if _local_rpc_backend is None:
        _local_rpc_backend = GPUBackend()
    backend = _local_rpc_backend
    if prompt is None:
        backend._load()
        yield 'metadata', {**backend.metadata(), 'simulated':False}
        yield 'complete', {'warmup':True}
        return
    if os.environ.get('MULTI_UNLORA_SPECIFICITY_DIAGNOSTIC') == '1' and not _local_rpc_diagnosed:
        from evaluation.specificity import run_specificity
        backend._load()
        run_specificity(backend.model, backend.tokenizer, n=8)
        _local_rpc_diagnosed = True
        volume.commit()
    cancelled = threading.Event()
    timer = threading.Timer(max(0, deadline-time.time()), cancelled.set)
    timer.daemon = True
    timer.start()
    try:
        yield from backend.stream(prompt, max_new_tokens, cancelled, sentence_limit=sentence_limit)
    finally:
        timer.cancel()


def register_local_rpc(deadline, *, manifest_path=None, diagnose=False):
    """A session-scoped generator reached only through authenticated Modal RPC."""
    environment = {'MULTI_UNLORA_DEMO_DEADLINE':str(deadline),
                   'MULTI_UNLORA_SPECIFICITY_DIAGNOSTIC':'1' if diagnose else '0'}
    if manifest_path is not None:
        environment['MULTI_UNLORA_MANIFEST'] = str(manifest_path)
    image = with_engine_sources(base_image.env(environment))
    return app.function(name='local_model_rpc', image=image,
        # Both fit the BF16 model and adapters. Avoid a queue for one GPU SKU.
        volumes={config.VOLUME_MOUNT:volume}, gpu=['L40S', 'A100-40GB'], timeout=300,
        # app.run and the absolute deadline still bound all paid idle time.
        max_containers=1, cpu=2, memory=16384, scaledown_window=900,
        is_generator=True)(local_model_rpc_generate)


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1200, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def tune_and_confirm():
    import json
    from evaluation.tuning import run_tuning_confirmation
    try:
        return json.loads(json.dumps(run_tuning_confirmation()))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def train_paired(steps: int = 120):
    from training.paired import run_paired_trial
    try:
        return run_paired_trial(steps=steps)
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_paired():
    from evaluation.paired_trial import evaluate_paired_trial
    try:
        return evaluate_paired_trial()
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=600, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_behavior():
    from evaluation.behavior_runner import run_behavior_diagnostic
    try:
        return run_behavior_diagnostic()
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def train_anchored(steps: int = 80):
    from training.anchored import run_anchored_trial
    try:
        return run_anchored_trial(steps=steps)
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_anchored():
    from evaluation.anchored_trial import run_anchored_quality
    try:
        return run_anchored_quality()
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def train_anchored_long():
    from training.anchored import run_anchored_trial
    try:
        return run_anchored_trial(steps=160,run_name='anchored_hall_v2')
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_anchored_long():
    from evaluation.anchored_trial import run_anchored_quality
    try:
        return run_anchored_quality(run_name='anchored_hall_v2',prior_run_names=('paired_hall_v1','anchored_hall_v1'))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1200, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_short_answers():
    from evaluation.short_answers import run_short_answers
    try:
        return run_short_answers()
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, timeout=300,
              max_containers=1, retries=0, cpu=1, memory=4096, scaledown_window=2)
def audit_training_data():
    from evaluation.data_audit import run_training_data_audit
    try:
        return run_training_data_audit()
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def train_matched():
    from training.anchored import run_anchored_trial
    try:
        return run_anchored_trial(steps=120,run_name='matched_hall_v1')
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_matched():
    from evaluation.anchored_trial import run_anchored_quality
    try:
        return run_anchored_quality(run_name='matched_hall_v1',prior_run_names=('paired_hall_v1','anchored_hall_v1','anchored_hall_v2'))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def train_negative():
    from training.anchored import run_anchored_trial
    try:
        return run_anchored_trial(steps=120,run_name='negative_hall_v1')
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def evaluate_negative():
    from evaluation.anchored_trial import run_anchored_quality
    try:
        return run_anchored_quality(run_name='negative_hall_v1',prior_run_names=('paired_hall_v1','anchored_hall_v1','anchored_hall_v2','matched_hall_v1'))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=2400, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def repair_roles():
    import json
    from training.role_repair import run_role_repair
    try:
        return json.loads(json.dumps(run_role_repair(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1800, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def repair_content_delta():
    import json
    from training.content_delta import run_content_delta
    try:
        return json.loads(json.dumps(run_content_delta(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=900, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def develop_freeform():
    import json
    from evaluation.freeform_trial import generate_phase
    try:
        return json.loads(json.dumps(generate_phase('development'),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1200, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def develop_factual_reference():
    import json
    from evaluation.factual_reference_trial import develop_factual_reference as generate
    try:
        return json.loads(json.dumps(generate(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=600, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def calibrate_factual_strength():
    import json
    from evaluation.strength_trial import calibrate_strength
    try:
        return json.loads(json.dumps(calibrate_strength(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=300, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def audit_factual_divergence():
    import json
    from evaluation.divergence_audit import audit_divergence
    try:
        return json.loads(json.dumps(audit_divergence(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=900, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def develop_reference_support():
    import json
    from evaluation.support_trial import develop_support
    try:
        return json.loads(json.dumps(develop_support(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=600, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def confirm_reference_support():
    import json
    from evaluation.support_trial import develop_support
    try:
        return json.loads(json.dumps(develop_support('confirmation'),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=500, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def develop_selective_subtraction():
    import json
    from evaluation.selective_trial import develop_selective
    try:
        return json.loads(json.dumps(develop_selective(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=600, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def confirm_selective_subtraction():
    import json
    from evaluation.selective_trial import develop_selective
    try:
        return json.loads(json.dumps(develop_selective('confirmation'),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=250, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def audit_shared_constraint():
    import json
    from evaluation.constraint_audit import audit_constraint
    try:
        return json.loads(json.dumps(audit_constraint(),allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=550, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def develop_raw_safety():
    import json
    from evaluation.safety_trial import run_safety_development
    try:
        return json.loads(json.dumps(run_safety_development(checkpoint=volume.commit), allow_nan=False))
    finally:
        volume.commit()


@app.function(image=engine_image, volumes={config.VOLUME_MOUNT: volume}, gpu="A100-40GB",
              timeout=1100, max_containers=1, retries=0, cpu=2, memory=16384, scaledown_window=2)
def develop_adversarial_safety():
    import json
    from evaluation.adversarial_safety import run_adversarial_safety
    try:
        return json.loads(json.dumps(run_adversarial_safety(checkpoint=volume.commit), allow_nan=False))
    finally:
        volume.commit()
