"""Reuse completed baselines and partial GVAR fits, with data/code checks."""
import hashlib
import json
from pathlib import Path

import pytest

from experiments.lotka_volterra.protocol import configuration, tasks
from experiments.lotka_volterra.reuse import (EXACT_SOURCES, compatible,
                                             import_results, resolve_source)
from experiments.shared import write_json, write_npz, digest

ROOT = Path(__file__).resolve().parents[1]


def fixture_source(path):
    path.mkdir(parents=True)
    config = configuration('smoke')
    spec = dict(experiment='14_LotkaVolterra', config=config,
                software={'torch':'test'}, upstream_commit='test', input_files={'a':'hash'})
    inputs = dict(sha256={'main_0.npz':'same-input'})
    sources = {name:name for name in EXACT_SOURCES}
    name = 'experiments/lotka_volterra/protocol.py'
    sources[name] = (ROOT/name).read_text(encoding='utf-8')
    old = dict(spec, config=dict(config, hidden=[8,32], budgets=[0, .3, 1, 2, 3]))
    write_json(path/'manifest.json', old)
    write_json(path/'inputs.json', inputs)
    write_json(path/'source_snapshot.json', sources)
    return config, spec, inputs, sources


def save_result(path, task):
    folder = path/'jobs'/task['id']
    write_npz(folder/'evaluation.npz', predictions=[1., 2.])
    write_json(folder/'metrics.json', dict(task,
        evaluation_sha256=hashlib.sha256((folder/'evaluation.npz').read_bytes()).hexdigest()))


def test_only_baselines_are_reused_including_one_finished_direction(tmp_path):
    source, destination = tmp_path/'old', tmp_path/'new'
    c, _, _, _ = fixture_source(source)
    destination.mkdir()
    pilot = tasks(c, 'pilot')
    gse = next(t for t in pilot if t['method']=='GSE-VAR')
    gvars = [t for t in pilot if t['method']=='GVAR']
    main = tasks(c, 'main', {'GSE-VAR':gse['profile'],'GVAR':gvars[0]['profile']})
    linear = next(t for t in main if t['method']=='Linear-VAR')
    for t in [gse,gvars[0],linear]:
        save_result(source, t)
    task = gvars[1]
    key = dict(method='GVAR', profile=task['profile'], seed=task['training_seed'],
               reverse=False, dataset=f"{task['phase']}_{task['replicate']}")
    cached = Path('jobs')/task['id']/'fits'/(digest(key)+'.npz')
    write_npz(source/cached, fit_spec=json.dumps(key), runtime_seconds=1., weight=[3.])
    before = {str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    assert import_results(source,destination,[gse,*gvars,linear]) == (2,1)
    assert not (destination/'jobs'/gse['id']).exists()
    assert (destination/cached).read_bytes() == (source/cached).read_bytes()
    assert not (destination/'jobs'/task['id']/'metrics.json').exists()
    assert not (destination/'jobs'/task['id']/'failure.json').exists()
    assert before == {str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    assert import_results(source,destination,[gse,*gvars,linear]) == (0,0)


def test_matching_proposed_pilot_results_are_reused_when_requested(tmp_path):
    source, destination = tmp_path/'old', tmp_path/'new'
    c,spec,inputs,sources = fixture_source(source)
    destination.mkdir()
    compatible(source,c,inputs,spec,sources,include_proposed=True)
    task = tasks(c,'pilot')[0]
    save_result(source,task)
    assert import_results(source,destination,[task],include_proposed=True) == (1,0)
    assert (destination/'jobs'/task['id']/'evaluation.npz').read_bytes() == (source/'jobs'/task['id']/'evaluation.npz').read_bytes()


def test_changed_proposed_model_implementation_cannot_be_reused(tmp_path):
    source = tmp_path/'old'
    c,spec,inputs,sources = fixture_source(source)
    with pytest.raises(ValueError,match='Proposed model implementation differs'):
        compatible(source,c,inputs,spec,dict(sources,**{'gse_var/model.py':'changed'}),include_proposed=True)


@pytest.mark.parametrize('kind',['input','software','setting','source'])
def test_incompatible_baselines_are_rejected(tmp_path,kind):
    source = tmp_path/'old'
    c,spec,inputs,sources = fixture_source(source)
    if kind=='input': inputs={'sha256':{'main_0.npz':'changed'}}
    elif kind=='software': spec=dict(spec,software={'torch':'different'})
    elif kind=='setting': c=dict(c,gvar_epochs=3)
    else: sources=dict(sources,**{EXACT_SOURCES[0]:'changed'})
    with pytest.raises(ValueError,match='differs|differ'):
        compatible(source,c,inputs,spec,sources)


def test_remote_redundant_cpu_fix_is_compatible(tmp_path):
    source = tmp_path/'old'
    c,spec,inputs,sources = fixture_source(source)
    snapshot=dict(sources)
    name='experiments/lotka_volterra/protocol.py'
    snapshot[name]=snapshot[name].replace('.values.numpy()', '.values.cpu().numpy()')
    write_json(source/'source_snapshot.json',snapshot)
    compatible(source,c,inputs,spec,sources)
    snapshot[name]=snapshot[name].replace('quantiles=20','quantiles=15')
    write_json(source/'source_snapshot.json',snapshot)
    with pytest.raises(ValueError,match='implementation differs'):
        compatible(source,c,inputs,spec,sources)


def test_environment_mismatch_reports_the_exact_saved_and_current_versions(tmp_path):
    source = tmp_path/'old'
    c,spec,inputs,sources = fixture_source(source)
    with pytest.raises(ValueError) as error:
        compatible(source,c,inputs,dict(spec,software={'torch':'changed'}),sources)
    assert "torch: saved='test', current='changed'" in str(error.value)


def test_project_resolution_finds_source_and_excludes_destination(tmp_path):
    project=tmp_path/'project'
    source=project/'results/14_LotkaVolterra/smoke_old'
    c,spec,inputs,sources=fixture_source(source)
    destination=project/'results/14_LotkaVolterra/smoke_new';destination.mkdir()
    assert resolve_source(project,destination,c,inputs,spec,sources)==source
    assert resolve_source(tmp_path,destination,c,inputs,spec,sources,include_proposed=True)==source
    with pytest.raises(ValueError,match='No compatible'):
        resolve_source(destination,destination,c,inputs,spec,sources)
