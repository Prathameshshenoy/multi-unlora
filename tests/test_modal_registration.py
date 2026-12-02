"""Validate the actual Modal endpoint decorators without cloud dispatch."""
import time
import pytest

pytest.importorskip('modal')


def test_budgeted_endpoint_registers_without_allocating_compute():
    from modal_engine import register_local_demo
    service = register_local_demo('test-session-token',time.time()+900)
    assert service is not None


def test_configurable_runtime_base_has_no_local_source_mounts():
    from modal_engine import base_image
    # This is the SDK's own build-order invariant, evaluated without network.
    base_image._assert_no_mount_layers()
    base_image.env({'MULTI_UNLORA_BACKEND':'gpu'})._assert_no_mount_layers()


def test_selected_bundle_cannot_run_canonical_specificity_diagnostic():
    from modal_engine import register_local_demo
    with pytest.raises(ValueError,match='canonical artifacts'):
        register_local_demo('test-token',time.time()+300,manifest_path='/vol/trial/manifest.json',diagnose=True)


def test_local_rpc_registers_without_creating_a_web_endpoint():
    from modal_engine import register_local_rpc
    service = register_local_rpc(time.time()+300, manifest_path='/vol/runs/demo_v1/manifest.json')
    assert service is not None
    assert callable(service.remote_gen)


def test_preparation_rpc_only_loads_weights(monkeypatch):
    import modal_engine
    class Backend:
        loaded = False
        def _load(self): self.loaded = True
        def metadata(self): return {'model_loaded': self.loaded, 'engine_state': 'warm'}
        def stream(self, *args, **kwargs): raise AssertionError('Preparation must not generate')
    backend = Backend()
    monkeypatch.setattr(modal_engine, '_local_rpc_backend', backend)
    monkeypatch.setenv('MULTI_UNLORA_DEMO_DEADLINE', str(time.time()+60))
    monkeypatch.setattr(modal_engine.modal, 'current_function_call_id', lambda: 'test-call')
    events = list(modal_engine.local_model_rpc_generate(None, 0, None))
    assert [event for event, _ in events] == ['rpc_started', 'metadata', 'complete']
    assert events[1][1]['model_loaded'] is True
    assert events[2][1] == {'warmup': True}
