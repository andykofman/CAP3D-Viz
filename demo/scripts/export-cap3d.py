"""Export the two public examples. Pass the CAP3D-Viz repository root."""
import json
from pathlib import Path
import sys

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from cap3d_viz.parser import StreamingCap3DParser

out = Path(__file__).resolve().parents[1] / 'public' / 'geometry'
out.mkdir(exist_ok=True)
for source, name, count in [
    ('0_0_0_34_107_MET1', 'stack', 29),
    ('large_test_10k', 'benchmark', 10000),
]:
    parser = StreamingCap3DParser(str(repo / 'examples' / (source + '.cap3d')))
    rows = []
    for b in parser.parse_blocks_streaming():
        assert not any([*b.v1[1:], b.v2[0], b.v2[2], *b.hvec[:2]])
        bounds = [*b.vertices.min(axis=0), *b.vertices.max(axis=0)]
        rows.append([int(b.type == 'conductor'), b.parent_name if name == 'stack' else '',
                     *(round(float(v), 6) for v in bounds)])
    assert len(rows) == count
    (out / (name + '.json')).write_text(json.dumps(rows, separators=(',', ':')) + '\n')
