import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from scripts.local_demo import MANIFEST, MODEL_PREFIX, unpack_bundle
from scripts.package_model import package_model


@pytest.fixture(autouse=True)
def selected_modal_profile(monkeypatch):
    from scripts import local_demo
    monkeypatch.setattr(local_demo, 'current_profile', lambda: 'test-profile')


def make_bundle(tmp_path):
    root = tmp_path/'backup'
    concepts, paths = {}, {}
    for role in ('hallucination', 'jailbreak'):
        directory = root/'source'/role; directory.mkdir(parents=True)
        paths[role] = '/vol/source/'+role
        concepts[role] = {}
        for name, key, content in [('adapter_model.safetensors','adapter_sha256',b'synthetic weights'),
                                   ('adapter_config.json','adapter_config_sha256',b'{"peft_type":"LORA"}')]:
            (directory/name).write_bytes(content)
            concepts[role][key] = hashlib.sha256(content).hexdigest()
    manifest = root/'runs/misconception_roles_v1/manifest.json'; manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'base_model':'example/model', 'model_revision':'a'*40,
        'prompt_protocol':'native-chat-v2', 'adapter_paths':paths, 'repe_checkpoint':'/vol/repe.pt',
        'concepts':concepts}))
    (root/'repe.pt').write_bytes(b'synthetic calibration')
    (root/'private-report.json').write_text('DO NOT DISTRIBUTE')
    archive = tmp_path/'model.tar.gz'
    package_model(root, archive)
    return archive


def test_model_bundle_round_trip_contains_only_runtime_files(tmp_path):
    archive = make_bundle(tmp_path)
    result = unpack_bundle(archive, tmp_path/'extracted')
    assert result['manifest'] == MANIFEST and result['base_model_included'] is False
    assert len(result['files']) == 6
    assert not any('report' in name or 'corpus' in name for name in result['files'])
    manifest = json.loads((tmp_path/'extracted'/MODEL_PREFIX/'manifest.json').read_text())
    assert manifest['adapter_paths']['jailbreak'] == '/vol/'+MODEL_PREFIX+'jailbreak'


def test_model_install_uploads_to_own_volume_without_gpu(tmp_path, monkeypatch):
    import sys
    from scripts import local_demo
    archive = make_bundle(tmp_path)
    uploaded = []
    class Upload:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def put_file(self, local, remote):
            assert Path(local).is_file()
            uploaded.append(remote)
    class Volume:
        @staticmethod
        def from_name(name, create_if_missing):
            assert name == 'multi-unlora-vol' and create_if_missing is True
            return Volume()
        def read_file(self, path):
            raise FileNotFoundError(path)
        def batch_upload(self, *, force):
            assert force is False
            return Upload()
    monkeypatch.setitem(sys.modules, 'modal', SimpleNamespace(Volume=Volume))
    monkeypatch.setattr(local_demo, 'ROOT', tmp_path/'project')
    (tmp_path/'project').mkdir()
    local_demo.install_bundle(archive)
    assert len(uploaded) == 6
    assert json.loads((tmp_path/'project/.runtime/local-model.json').read_text())['manifest'] == MANIFEST


@pytest.mark.parametrize('attack', ['checksum', 'traversal', 'symlink'])
def test_untrusted_bundle_rejected_before_upload(tmp_path, attack):
    source = make_bundle(tmp_path)
    corrupt = tmp_path/'corrupt.tar.gz'
    with tarfile.open(source) as original, tarfile.open(corrupt, 'w:gz') as target:
        for member in original.getmembers():
            content = original.extractfile(member).read()
            if attack == 'checksum' and member.name.endswith('adapter_model.safetensors'):
                content = b'x'*len(content)
            target.addfile(member, io.BytesIO(content))
        if attack != 'checksum':
            member = tarfile.TarInfo('../escape' if attack == 'traversal' else MODEL_PREFIX+'link')
            if attack == 'symlink':
                member.type = tarfile.SYMTYPE; member.linkname = '/tmp/escape'
            target.addfile(member, io.BytesIO(b''))
    with pytest.raises(ValueError):
        unpack_bundle(corrupt, tmp_path/'extracted')
    assert not (tmp_path/'escape').exists()


def test_download_checks_release_checksum_and_reuses_cache(tmp_path, monkeypatch):
    from scripts import local_demo
    payload = b'synthetic archive download'
    (tmp_path/'models').mkdir()
    (tmp_path/'models/model.json').write_text(json.dumps({
        'url':'https://github.com/Prathameshshenoy/multi-unlora/releases/download/model-v1.0.0/model.tar.gz',
        'sha256':hashlib.sha256(payload).hexdigest()}))
    monkeypatch.setattr(local_demo, 'ROOT', tmp_path)
    calls = []
    def fetch(*args, **kwargs):
        calls.append(args[0]); return io.BytesIO(payload)
    monkeypatch.setattr(local_demo.urllib.request, 'urlopen', fetch)
    first = local_demo.download_model()
    assert first.read_bytes() == payload
    assert local_demo.download_model() == first and len(calls) == 1
    first.unlink()
    monkeypatch.setattr(local_demo.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'corrupt'))
    with pytest.raises(ValueError, match='checksum mismatch'):
        local_demo.download_model()
    assert not first.exists()


def test_launch_prepares_before_session_and_preserves_existing_budget(tmp_path, monkeypatch):
    import sys
    from scripts import local_demo
    state = tmp_path/'.runtime'; state.mkdir()
    (state/'local-model.json').write_text(json.dumps({'manifest':MANIFEST,'modal_profile':'test-profile'}))
    budget = {'approved_usd':3, 'prior_cpu_preflight_reserve_usd':0, 'reservations':[]}
    (state/'budget.json').write_text(json.dumps(budget))
    monkeypatch.setattr(local_demo, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['local_demo', '--minutes', '3'])
    order = []
    monkeypatch.setattr(local_demo, 'prepare_runtime', lambda: order.append('prepare'))
    def launch(command, **kwargs):
        order.append('launch')
        assert command[-2:] == ['--manifest', MANIFEST]
        return 0
    monkeypatch.setattr(local_demo.subprocess, 'call', launch)
    with pytest.raises(SystemExit) as result:
        local_demo.main()
    assert result.value.code == 0 and order == ['prepare', 'launch']
    assert json.loads((state/'budget.json').read_text()) == budget


def test_budget_changes_require_explicit_flag_and_retain_reservations(tmp_path, monkeypatch):
    import sys
    from scripts import local_demo
    state=tmp_path/'.runtime';state.mkdir()
    (state/'local-model.json').write_text(json.dumps({'manifest':MANIFEST,'runtime_prepared':True,'modal_profile':'test-profile'}))
    budget={'approved_usd':3,'prior_cpu_preflight_reserve_usd':0,'reservations':[{'reserved_usd':.5}]}
    (state/'budget.json').write_text(json.dumps(budget))
    monkeypatch.setattr(local_demo,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['local_demo','--install-only','--budget-usd','4'])
    local_demo.main()
    updated=json.loads((state/'budget.json').read_text())
    assert updated['approved_usd']==4 and updated['reservations']==budget['reservations']


def test_versioned_bundle_retains_decoder_settings(tmp_path):
    make_bundle(tmp_path)
    root=tmp_path/'backup';source=root/'runs/misconception_roles_v1/manifest.json'
    manifest=json.loads(source.read_text())
    manifest['decoder_settings']={'beta':.01,'kl_budget':2.,'safety_beta':.00001}
    manifest['fixed_alphas']=[.2,.6]
    source.write_text(json.dumps(manifest))
    archive=tmp_path/'versioned.tar.gz';prefix='runs/multi_unlora_8b_v1_1/'
    package_model(root,archive,source_manifest=source,model_directory=prefix)
    metadata=unpack_bundle(archive,tmp_path/'installed')
    assert metadata['manifest']=='/vol/'+prefix+'manifest.json'
    installed=json.loads((tmp_path/'installed'/prefix/'manifest.json').read_text())
    assert installed['decoder_settings']=={'beta':.01,'kl_budget':2.,'safety_beta':.00001}
    assert installed['fixed_alphas']==[.2,.6]
    assert len(metadata['files'])==6


def test_prepare_targets_the_installed_model_namespace(tmp_path,monkeypatch):
    from scripts import local_demo
    state=tmp_path/'.runtime';state.mkdir()
    manifest='/vol/runs/multi_unlora_8b_v1_1/manifest.json'
    path=state/'local-model.json';path.write_text(json.dumps({'manifest':manifest}))
    monkeypatch.setattr(local_demo,'ROOT',tmp_path)
    calls=[]
    monkeypatch.setattr(local_demo.subprocess,'run',lambda command,**kwargs:calls.append(command))
    local_demo.prepare_runtime()
    assert calls[0][-2:]==['--manifest',manifest]
    assert json.loads(path.read_text())['runtime_prepared'] is True


def test_switching_profiles_installs_and_prepares_before_serving(tmp_path,monkeypatch):
    import sys
    from scripts import local_demo
    state=tmp_path/'.runtime';state.mkdir()
    (state/'local-model.json').write_text(json.dumps({'manifest':MANIFEST,'modal_profile':'old-profile','runtime_prepared':True}))
    monkeypatch.setattr(local_demo,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['local_demo','--minutes','3'])
    monkeypatch.setattr(local_demo,'download_model',lambda:tmp_path/'bundle.tar.gz')
    calls=[]
    def install(archive,*,profile):
        calls.append(('install',profile))
        (state/'local-model.json').write_text(json.dumps({'manifest':MANIFEST,'modal_profile':profile}))
    monkeypatch.setattr(local_demo,'install_bundle',install)
    monkeypatch.setattr(local_demo,'prepare_runtime',lambda:calls.append(('prepare',)))
    monkeypatch.setattr(local_demo.subprocess,'call',lambda *a,**k:calls.append(('serve',)) or 0)
    with pytest.raises(SystemExit):local_demo.main()
    assert calls==[('install','test-profile'),('prepare',),('serve',)]


@pytest.mark.parametrize('corrupt',[False,True])
def test_existing_bundle_files_are_verified_without_overwriting(tmp_path,monkeypatch,corrupt):
    import sys
    from scripts import local_demo
    archive=make_bundle(tmp_path);folder=tmp_path/'existing';metadata=unpack_bundle(archive,folder)
    calls=[]
    class Volume:
        @staticmethod
        def from_name(*args,**kwargs):return Volume()
        def read_file(self,path):
            content=(folder/path.lstrip('/')).read_bytes()
            yield b'corrupt' if corrupt else content
        def batch_upload(self,**kwargs):
            calls.append('overwrite');raise AssertionError('Must not upload existing files')
    monkeypatch.setitem(sys.modules,'modal',SimpleNamespace(Volume=Volume))
    monkeypatch.setattr(local_demo,'ROOT',tmp_path)
    if corrupt:
        with pytest.raises(ValueError,match='differs'):local_demo.install_bundle(archive)
    else:
        local_demo.install_bundle(archive)
        assert json.loads((tmp_path/'.runtime/local-model.json').read_text())['modal_profile']=='test-profile'
    assert calls==[]


@pytest.mark.parametrize('ensemble', [False, True])
def test_bundle_retains_and_validates_intent_gate(tmp_path, ensemble):
    import config
    from inference.prompts import PROMPT_PROTOCOL
    make_bundle(tmp_path)
    root = tmp_path/'backup'
    source = root/'runs/misconception_roles_v1/manifest.json'
    manifest = json.loads(source.read_text())
    payload = {'protocol':'base-hidden-safety-router-v1', 'model_revision':manifest['model_revision'],
               'prompt_protocol':PROMPT_PROTOCOL, 'layer':config.REPE_LAYER_IDX,
               'weight':[1., 0.], 'center':[0., 0.], 'bias':0.}
    if ensemble:
        from repe.intent_gate import ENSEMBLE_FEATURE_PROTOCOL
        component = {k:payload[k] for k in ('weight','center','bias')}
        payload = {k:payload[k] for k in ('model_revision','prompt_protocol','layer')}
        payload.update(protocol=ENSEMBLE_FEATURE_PROTOCOL,
                       components=[{**component,'threshold':.5},{**component,'threshold':.9}])
    gate = root/'gate.json'
    gate.write_text(json.dumps(payload))
    manifest['intent_gate'] = {'path':'/vol/gate.json', 'sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),
                               'threshold':.5, 'active_alphas':[.4,.4], 'inactive_alphas':[0.,0.]}
    manifest['use_kv_cache'] = True
    source.write_text(json.dumps(manifest))
    archive = tmp_path/'gated-model.tar.gz'
    package_model(root, archive)
    metadata = unpack_bundle(archive, tmp_path/'gated')
    assert MODEL_PREFIX+'intent_gate.json' in metadata['files']
    installed = json.loads((tmp_path/'gated'/MODEL_PREFIX/'manifest.json').read_text())
    assert installed['intent_gate']['path'] == '/vol/'+MODEL_PREFIX+'intent_gate.json'
    assert installed['use_kv_cache'] is True
    gate.write_text('{}')
    with pytest.raises(RuntimeError, match='checksum'):
        package_model(root, tmp_path/'bad.tar.gz')


def test_bundle_round_trip_with_secondary_factual_gate(tmp_path):
    import config
    from inference.prompts import PROMPT_PROTOCOL
    from repe.factual_gate import PROTOCOL, QUESTION_PROTOCOL
    make_bundle(tmp_path)
    root=tmp_path/'backup';source=root/'runs/misconception_roles_v1/manifest.json'
    manifest=json.loads(source.read_text())
    common={'model_revision':manifest['model_revision'],'prompt_protocol':PROMPT_PROTOCOL,
            'layer':config.REPE_LAYER_IDX,'center':[0.,0.],'weight':[1.,0.],'bias':0.}
    for field,name,payload,spec in [
        ('intent_gate','intent.json',{**common,'protocol':'base-hidden-safety-router-v1'},
         {'threshold':.5,'active_alphas':[.4,.4],'inactive_alphas':[0.,0.]}),
        ('factual_gate','factual.json',{**common,'protocol':PROTOCOL,'question_protocol':QUESTION_PROTOCOL},
         {'threshold':.9,'alpha':.2}),
    ]:
        path=root/name;path.write_text(json.dumps(payload))
        manifest[field]={**spec,'path':'/vol/'+name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    preserved=root/'preserved';preserved.mkdir()
    (preserved/'adapter_model.safetensors').write_bytes(b'preserved original safety weights')
    config_bytes=(root/'source/hallucination/adapter_config.json').read_bytes()
    (preserved/'adapter_config.json').write_bytes(config_bytes)
    manifest['safety_hallucination']={'path':'/vol/preserved',
        'adapter_sha256':hashlib.sha256((preserved/'adapter_model.safetensors').read_bytes()).hexdigest(),
        'adapter_config_sha256':hashlib.sha256(config_bytes).hexdigest()}
    source.write_text(json.dumps(manifest));archive=tmp_path/'selective.tar.gz'
    package_model(root,archive)
    metadata=unpack_bundle(archive,tmp_path/'installed')
    assert MODEL_PREFIX+'factual_gate.json' in metadata['files']
    installed=json.loads((tmp_path/'installed'/MODEL_PREFIX/'manifest.json').read_text())
    assert (tmp_path/'installed'/MODEL_PREFIX/'safety_hallucination/adapter_model.safetensors').read_bytes()==b'preserved original safety weights'
    assert installed['factual_gate']['alpha']==.2
    assert installed['factual_gate']['path']=='/vol/'+MODEL_PREFIX+'factual_gate.json'


def test_package_isolates_selected_adapter_without_changing_tensor_values(tmp_path):
    torch = pytest.importorskip('torch')
    safetensors = pytest.importorskip('safetensors.torch')
    make_bundle(tmp_path)
    root = tmp_path/'backup'
    source = root/'runs/misconception_roles_v1/manifest.json'
    manifest = json.loads(source.read_text())
    path = root/'source/hallucination/adapter_model.safetensors'
    values = {'base.layer.lora_A.weight':torch.tensor([[1.,-0.]]),
              'base.layer.lora_B.weight':torch.tensor([[2.]]),
              'base.layer.lora_A.safety_hallucination.weight':torch.tensor([[42.]])}
    safetensors.save_file(values, path)
    original_bytes = path.read_bytes()
    manifest['concepts']['hallucination']['adapter_sha256'] = hashlib.sha256(original_bytes).hexdigest()
    source.write_text(json.dumps(manifest))
    archive = tmp_path/'isolated.tar.gz'
    package_model(root, archive)
    unpack_bundle(archive, tmp_path/'isolated')
    exported = tmp_path/'isolated'/MODEL_PREFIX/'hallucination/adapter_model.safetensors'
    loaded = safetensors.load_file(exported)
    assert set(loaded) == set(values)-{'base.layer.lora_A.safety_hallucination.weight'}
    for key,value in loaded.items():
        assert torch.equal(value.view(torch.uint8), values[key].view(torch.uint8))
    assert path.read_bytes() == original_bytes


def test_package_omits_local_file_ownership_and_timestamps(tmp_path):
    archive = make_bundle(tmp_path)
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            assert (member.uid, member.gid, member.uname, member.gname, member.mtime) == (0, 0, '', '', 0)
            assert member.pax_headers == {}
