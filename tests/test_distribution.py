import json
import pytest
from catpipe_app import project, sketch, workbench
from catpipe_engine.campaign import normalize

def test_template_only(tmp_path):
    project.init(tmp_path, template='network-131')
    assert {p.name for p in tmp_path.iterdir()} == {'catpipe.toml', 'reactions.json'}
    species, tasks = normalize(json.loads((tmp_path/'reactions.json').read_text()))
    assert len(tasks) == 131 and len(species) == 58

def test_requires_slab():
    with pytest.raises(ValueError, match='结构文件'):
        sketch.load({})
    with pytest.raises(ValueError, match='结构文件'):
        workbench.edit(dict(action='slab', template='co', preset='standard', model='', slab='', settings={}))

def test_public_example(tmp_path):
    from ase.io import read
    from catpipe_app.__main__ import main
    main(['init',str(tmp_path),'--template','co','--example-surface'])
    slab = read(tmp_path/'surface.vasp')
    assert len(slab)==24 and set(slab.symbols)=={'Fe'}
    assert len(set(slab.positions[:,2].round(5))) == 6
    assert len(list(project.DATA.glob('*.vasp'))) == 1
    assert set(slab.cell.lengths()[:2].round(3)) == {5.74}
    main(['check','-c',str(tmp_path/'catpipe.toml'),'--no-model'])
