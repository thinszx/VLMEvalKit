"""Tests for the SpeechSense dataset integration."""
import importlib
import importlib.util
import json
import os
import pickle
import sys
import tempfile
from types import ModuleType
from unittest import mock

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Helpers: load the speechsense module with minimal stubs
# ---------------------------------------------------------------------------
LABEL_NAMES = [
    'confident', 'nervous', 'warm', 'apathetic',
    'passionate', 'impatient', 'sarcastic', 'neutral',
]


class _FakeTextBaseDataset:
    """Minimal stub for TextBaseDataset to allow SpeechSense to inherit."""
    MODALITY = 'TEXT'
    DATASET_URL = {}
    DATASET_MD5 = {}

    def __init__(self, dataset='MMBench', **kwargs):
        self.dataset_name = dataset
        data = self.load_data(dataset)
        data['index'] = [str(x) for x in data['index']]
        if hasattr(data['index'].iloc[0], 'isdigit') and all(
            isinstance(x, (int, np.integer)) or (isinstance(x, str) and x.isdigit())
            for x in data['index']
        ):
            try:
                data['index'] = [int(x) for x in data['index']]
            except (ValueError, TypeError):
                pass
        self.data = data
        self.post_build(dataset)

    def post_build(self, dataset):
        pass

    def load_data(self, dataset):
        raise NotImplementedError

    def build_prompt(self, line):
        raise NotImplementedError

    def evaluate(self, eval_file, **judge_kwargs):
        raise NotImplementedError

    @classmethod
    def supported_datasets(cls):
        return list(cls.DATASET_URL)


def _setup_stubs():
    """Set up minimal stubs for vlmeval.smp and vlmeval.dataset.text_base."""
    # Create vlmeval package
    if 'vlmeval' not in sys.modules:
        vlmeval = ModuleType('vlmeval')
        vlmeval.__path__ = []
        sys.modules['vlmeval'] = vlmeval

    # Create vlmeval.smp with needed functions
    smp = ModuleType('vlmeval.smp')
    smp.LMUDataRoot = lambda: os.path.join(tempfile.gettempdir(), 'vlmeval_data_test')
    smp.dump = mock.MagicMock()
    smp.get_intermediate_file_path = lambda ef, suffix, ext: f'{ef}{suffix}.{ext}'
    sys.modules['vlmeval.smp'] = smp
    sys.modules['vlmeval'].smp = smp

    # Create vlmeval.dataset package
    dataset_pkg = ModuleType('vlmeval.dataset')
    dataset_pkg.__path__ = []
    sys.modules['vlmeval.dataset'] = dataset_pkg
    sys.modules['vlmeval'].dataset = dataset_pkg

    # Create vlmeval.dataset.text_base with FakeTextBaseDataset
    text_base = ModuleType('vlmeval.dataset.text_base')
    text_base.TextBaseDataset = _FakeTextBaseDataset
    sys.modules['vlmeval.dataset.text_base'] = text_base


def _load_speechsense_module():
    """Load the real speechsense module."""
    _setup_stubs()

    # Load the real module
    spec = importlib.util.spec_from_file_location(
        'vlmeval.dataset.speechsense',
        'vlmeval/dataset/speechsense.py',
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules['vlmeval.dataset.speechsense'] = mod

    # Override load for tests
    original_load = _make_mock_load()
    # Patch vlmeval.smp.load to use our mock
    smp = sys.modules['vlmeval.smp']
    smp.load = original_load

    spec.loader.exec_module(mod)
    return mod


def _make_mock_load():
    """Create a mock load function that reads JSONL."""
    def _load(f, fmt=None):
        if not os.path.exists(f):
            raise FileNotFoundError(f)
        records = []
        with open(f, 'r', encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    return _load


def _make_test_jsonl(path, records):
    with open(path, 'w') as f:
        for rec in records:
            f.write(json.dumps(rec) + '\n')


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestSpeechSenseConstants:
    def test_label_names(self):
        mod = _load_speechsense_module()
        assert mod.LABEL_NAMES == LABEL_NAMES
        assert len(mod.LABEL_NAMES) == 8

    def test_label_name_map(self):
        mod = _load_speechsense_module()
        assert mod.LABEL_NAME_MAP['Confident'] == 0
        assert mod.LABEL_NAME_MAP['Nervous'] == 1
        assert mod.LABEL_NAME_MAP['Warm'] == 2
        assert mod.LABEL_NAME_MAP['Apathetic'] == 3
        assert mod.LABEL_NAME_MAP['Passionate'] == 4
        assert mod.LABEL_NAME_MAP['Impatient'] == 5
        assert mod.LABEL_NAME_MAP['Sarcastic'] == 6
        assert mod.LABEL_NAME_MAP['Neutral'] == 7

    def test_supported_datasets(self):
        mod = _load_speechsense_module()
        assert 'SpeechSense' in mod.SpeechSense.supported_datasets()

    def test_modality(self):
        mod = _load_speechsense_module()
        assert mod.SpeechSense.MODALITY == 'AUDIO'

    def test_type(self):
        mod = _load_speechsense_module()
        assert mod.SpeechSense.TYPE == 'MCQ'


class TestSpeechSenseParsePrediction:
    def test_parse_by_name(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        assert ds._parse_prediction('confident') == 0
        assert ds._parse_prediction('nervous') == 1
        assert ds._parse_prediction('warm') == 2
        assert ds._parse_prediction('apathetic') == 3
        assert ds._parse_prediction('passionate') == 4
        assert ds._parse_prediction('impatient') == 5
        assert ds._parse_prediction('sarcastic') == 6
        assert ds._parse_prediction('neutral') == 7

    def test_parse_case_insensitive(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        assert ds._parse_prediction('CONFIDENT') == 0
        assert ds._parse_prediction('Neutral') == 7

    def test_parse_by_integer(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        assert ds._parse_prediction('0') == 0
        assert ds._parse_prediction('5') == 5
        assert ds._parse_prediction('7') == 7

    def test_parse_fallback_to_zero(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        assert ds._parse_prediction('unknown') == 0
        assert ds._parse_prediction('') == 0

    def test_parse_out_of_range_integer(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        assert ds._parse_prediction('8') == 0


class TestSpeechSenseBuildPrompt:
    def test_build_prompt_text(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        prompt = ds._build_prompt_text()
        assert 'emotional tone' in prompt
        assert 'confident' in prompt
        assert 'Answer with only one word' in prompt

    def test_build_prompt_from_line(self):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        line = {'question': 'Test question?', 'index': 0}
        msgs = ds.build_prompt(line)
        assert len(msgs) == 1
        assert msgs[0]['type'] == 'text'
        assert msgs[0]['value'] == 'Test question?'


class TestSpeechSenseEvaluate:
    def _make_eval_file(self, tmp_path, predictions, answers):
        eval_data = pd.DataFrame({
            'index': list(range(len(predictions))),
            'prediction': predictions,
            'answer': answers,
        })
        eval_file = str(tmp_path / 'eval.pkl')
        with open(eval_file, 'wb') as f:
            pickle.dump(eval_data, f)
        return eval_file, eval_data

    def test_evaluate_perfect_predictions(self, tmp_path):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)

        eval_file, eval_data = self._make_eval_file(
            tmp_path, LABEL_NAMES, list(range(8))
        )

        mod.load = lambda f, **kw: eval_data
        result = ds.evaluate(eval_file)
        assert result['macro_f1'].iloc[0] == 100.0
        assert result['accuracy'].iloc[0] == 100.0

    def test_evaluate_all_wrong(self, tmp_path):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)

        answers = [1, 2, 3, 4, 5, 6, 7, 0]
        eval_file, eval_data = self._make_eval_file(
            tmp_path, ['confident'] * 8, answers
        )

        mod.load = lambda f, **kw: eval_data
        result = ds.evaluate(eval_file)
        assert result['accuracy'].iloc[0] == 12.5
        macro_f1 = result['macro_f1'].iloc[0]
        assert 0 <= macro_f1 <= 25

    def test_evaluate_macro_f1_zero_division(self, tmp_path):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)

        eval_file, eval_data = self._make_eval_file(
            tmp_path, ['confident'] * 8, [0] * 8
        )

        mod.load = lambda f, **kw: eval_data
        result = ds.evaluate(eval_file)
        assert result['accuracy'].iloc[0] == 100.0
        assert result['macro_f1'].iloc[0] == 12.5

    def test_evaluate_per_class_f1_keys(self, tmp_path):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)

        eval_file, eval_data = self._make_eval_file(
            tmp_path, LABEL_NAMES, list(range(8))
        )

        mod.load = lambda f, **kw: eval_data
        result = ds.evaluate(eval_file)
        for name in LABEL_NAMES:
            assert f'f1_{name}' in result.columns

    def test_evaluate_missing_prediction_column(self, tmp_path):
        mod = _load_speechsense_module()
        ds = mod.SpeechSense.__new__(mod.SpeechSense)

        eval_data = pd.DataFrame({'index': [0], 'answer': [0]})
        eval_file = str(tmp_path / 'eval.pkl')
        with open(eval_file, 'wb') as f:
            pickle.dump(eval_data, f)

        mod.load = lambda f, **kw: eval_data
        with pytest.raises(AssertionError, match='prediction'):
            ds.evaluate(eval_file)


class TestSpeechSenseLoadData:
    def test_load_data_with_jsonl(self, tmp_path):
        mod = _load_speechsense_module()

        data_dir = tmp_path / 'SpeechSense'
        data_dir.mkdir()
        test_file = data_dir / 'test_set_label.jsonl'
        records = [
            {'audio_path': 'test_001.wav', 'label': 'Confident'},
            {'audio_path': 'test_002.wav', 'label': 'Neutral'},
            {'audio_path': 'test_003.wav', 'label': 'Sarcastic'},
        ]
        _make_test_jsonl(str(test_file), records)

        original_root = mod.LMUDataRoot
        mod.LMUDataRoot = lambda: str(tmp_path)

        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        ds.dataset_name = 'SpeechSense'
        data = ds.load_data('SpeechSense')
        assert len(data) == 3
        assert data.iloc[0]['label'] == 0
        assert data.iloc[1]['label'] == 7
        assert data.iloc[2]['label'] == 6
        assert 'question' in data.columns
        assert 'answer' in data.columns

        mod.LMUDataRoot = original_root

    def test_load_data_missing_file(self):
        mod = _load_speechsense_module()
        original_root = mod.LMUDataRoot
        mod.LMUDataRoot = lambda: '/nonexistent/path'

        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        ds.dataset_name = 'SpeechSense'
        with pytest.raises(Exception):
            ds.load_data('SpeechSense')

        mod.LMUDataRoot = original_root

    def test_load_data_unknown_label(self, tmp_path):
        mod = _load_speechsense_module()

        data_dir = tmp_path / 'SpeechSense'
        data_dir.mkdir()
        test_file = data_dir / 'test_set_label.jsonl'
        records = [{'audio_path': 'test_001.wav', 'label': 'UnknownLabel'}]
        _make_test_jsonl(str(test_file), records)

        original_root = mod.LMUDataRoot
        mod.LMUDataRoot = lambda: str(tmp_path)

        ds = mod.SpeechSense.__new__(mod.SpeechSense)
        ds.dataset_name = 'SpeechSense'
        with pytest.raises(ValueError, match='Unknown label'):
            ds.load_data('SpeechSense')

        mod.LMUDataRoot = original_root
