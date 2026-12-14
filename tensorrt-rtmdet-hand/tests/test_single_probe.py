# 单点实验必须保持两个正式输出，不得意外累积其他观测点。
import sys
import unittest
from pathlib import Path
import onnx
from onnx import helper, TensorProto
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from single_probe import expose_one


class SingleProbeTests(unittest.TestCase):
    def make_model(self):
        graph = helper.make_graph(
            [helper.make_node('Identity', ['input'], ['probe']),
             helper.make_node('Identity', ['probe'], ['1442']),
             helper.make_node('Identity', ['probe'], ['1415'])],
            'test',
            [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info('1442', TensorProto.FLOAT, [1, 2]),
             helper.make_tensor_value_info('1415', TensorProto.FLOAT, [1, 2])]
        )
        return helper.make_model(graph)

    def test_one_output_and_no_source_mutation(self):
        model = self.make_model()
        result = expose_one(model, 'probe')
        self.assertEqual([o.name for o in result.graph.output], ['1442', '1415', 'probe'])
        self.assertEqual(len(model.graph.output), 2)
        onnx.checker.check_model(result)

    def test_unknown_and_existing(self):
        for name in ['missing', '1442']:
            with self.assertRaises(ValueError):
                expose_one(self.make_model(), name)

    def test_reject_multiple_existing_probes(self):
        model = expose_one(self.make_model(), 'probe')
        with self.assertRaises(ValueError):
            expose_one(model, 'input')
