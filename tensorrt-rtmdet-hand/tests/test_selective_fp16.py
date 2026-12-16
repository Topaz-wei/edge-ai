# 本文件验证模块划分覆盖共享 Head，且精度审计拒绝仍使用 INT8 的受保护卷积。
import json
import sys
import tempfile
import unittest
from pathlib import Path

import onnx

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / 'scripts')
)
from detector_reference import ROOT
from run_selective_fp16 import module_plan
from analyze_selective_fp16 import precision_audit, gate_passed


class SelectiveTests(unittest.TestCase):
    def test_partition_includes_shared_head(self):
        model = onnx.load(str(ROOT / 'models/rtmdet_hand_pre_nms.onnx'))
        plan = module_plan(model)
        groups = [set(plan[name]['nodes']) for name in ['backbone', 'neck', 'head']]
        self.assertEqual(
            set.union(*groups),
            {node.name for node in model.graph.node}
        )
        self.assertEqual(
            sum(len(group) for group in groups),
            len(model.graph.node)
        )
        for name in ['Conv_289', 'Conv_295', 'Conv_301', 'Conv_319', 'Conv_388', 'Concat_528']:
            self.assertIn(
                name,
                plan['head']['nodes']
            )
        self.assertEqual(
            plan['head']['input_boundaries'],
            ['1001', '1039', '1077']
        )
        self.assertTrue(set(plan['stem_stage1']['nodes']) < set(plan['backbone']['nodes']))

    def test_reject_int8_protected_convolution(self):
        config = {'ranges': [], 'constraints': [{'name': 'Conv_3', 'op': 'Conv', 'precision': 'fp16'}]}
        application = {'ranges': [], 'range_count': 0, 'constraint_count': 1,
                       'constraints': [{'name': 'Conv_3', 'precision': 'fp16'}]}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'application.json').write_text(json.dumps(application))
            # Conv_30不能冒充Conv_3的映射证据。
            for name, kind in [('Conv_3', 'Int8'), ('Conv_30', 'Half')]:
                (folder / 'layers.json').write_text(json.dumps({'Layers': [
                    {'Name': name, 'Inputs': [], 'Outputs': [], 'Weights': {'Type': kind}}
                ]}))
                with self.assertRaises(ValueError):
                    precision_audit(
                        folder,
                        config
                    )

    def test_strict_gate_requires_geometry_and_scores(self):
        gate = {'missing': 0, 'extra': 0, 'min_iou': .95,
                'max_score_delta': .02, 'max_center_normalized': .01}
        row = dict(gate)
        self.assertTrue(gate_passed(
            row,
            gate
        ))
        for key, value in [('missing', 1), ('extra', 1), ('min_iou', .94),
                           ('max_score_delta', .021), ('max_center_normalized', .011)]:
            self.assertFalse(gate_passed(
                {**row, key: value},
                gate
            ))


if __name__ == '__main__':
    unittest.main()
