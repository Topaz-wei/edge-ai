# 检查Inspector范围覆盖审计不会把Concat局部写入或FP32边界误报为INT8。
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_range_intervention import inspector_summary, inspector_difference


class InspectorTest(unittest.TestCase):
    def test_partial_concat_and_whole_reformat(self):
        shape = [1, 32, 80, 80]
        input_shape = [1, 3, 320, 320]
        targets = [{'tensor': '744', 'shape': shape}, {'tensor': 'input', 'shape': input_shape}]
        layers = [
            {'Name': 'partial', 'LayerType': 'Reformat', 'Inputs': [],
             'Outputs': [{'Name': '744', 'Dimensions': [1, 16, 80, 80], 'Format/Datatype': 'Int8'}]},
            {'Name': 'input_copy', 'LayerType': 'Reformat',
             'Inputs': [{'Name': 'input', 'Dimensions': input_shape, 'Format/Datatype': 'FP32'}],
             'Outputs': [{'Name': 'generated', 'Dimensions': input_shape, 'Format/Datatype': 'Int8'}]}
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'layers.json'
            path.write_text(json.dumps({'Layers': layers}))
            result = inspector_summary(
                path,
                targets,
                {'744': shape, 'input': input_shape}
            )
        self.assertEqual(result['target_status_counts'], {'unresolved': 1, 'confirmed_int8': 1})

    def test_tactic_changes_are_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ['a.json', 'b.json']]
            for value, path in enumerate(paths):
                path.write_text(json.dumps({'Layers': [{'Name': 'conv', 'TacticValue': value}]}))
            result = inspector_difference(
                paths[0],
                paths[1]
            )
        self.assertEqual(result['changed_layers'][0]['changes']['TacticValue'], {'before': 0, 'after': 1})


if __name__ == '__main__':
    unittest.main()
