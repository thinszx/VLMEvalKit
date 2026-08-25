import os
import os.path as osp
import warnings

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.metrics import f1_score

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .text_base import TextBaseDataset


LABEL_NAMES = [
    'confident', 'nervous', 'warm', 'apathetic',
    'passionate', 'impatient', 'sarcastic', 'neutral',
]

LABEL_NAME_TO_ID = {name: idx for idx, name in enumerate(LABEL_NAMES)}

# Test set uses capitalized labels
LABEL_NAME_MAP = {name.capitalize(): idx for idx, name in enumerate(LABEL_NAMES)}


class SpeechSense(TextBaseDataset):
    MODALITY = 'AUDIO'
    TYPE = 'MCQ'

    DATASET_URL = {
        'SpeechSense': 'https://huggingface.co/datasets/BruceW13/SpeechSense',
    }

    DATASET_MD5 = {}

    HF_REPO_ID = 'BruceW13/SpeechSense'
    HF_REVISION = '10398840aaeef8297bfe3fe7038e369ce6c7bfa4'
    HF_TEST_FILE = 'test_set_label.jsonl'

    @classmethod
    def supported_datasets(cls):
        return ['SpeechSense']

    def load_data(self, dataset):
        data_root = LMUDataRoot()
        dataset_dir = osp.join(data_root, 'SpeechSense')
        test_file = osp.join(dataset_dir, self.HF_TEST_FILE)

        if not osp.exists(test_file):
            os.makedirs(dataset_dir, exist_ok=True)
            try:
                snapshot_download(
                    repo_id=self.HF_REPO_ID,
                    repo_type='dataset',
                    revision=self.HF_REVISION,
                    local_dir=dataset_dir,
                    local_dir_use_symlinks=False,
                )
            except Exception as e:
                warnings.warn(f'Failed to download SpeechSense dataset: {e}')
                raise

        if not osp.exists(test_file):
            raise FileNotFoundError(
                f'SpeechSense test file not found at {test_file}. '
                f'Please download the dataset from {self.HF_REPO_ID}'
            )

        records = load(test_file)
        data = []
        for idx, rec in enumerate(records):
            label_str = rec['label']
            label_id = LABEL_NAME_MAP.get(label_str)
            if label_id is None:
                raise ValueError(f'Unknown label: {label_str}')
            data.append({
                'index': idx,
                'audio_path': rec.get('audio_path', ''),
                'label': label_id,
                'label_name': label_str,
                'question': self._build_prompt_text(),
                'answer': label_id,
            })

        return pd.DataFrame(data)

    def _build_prompt_text(self):
        labels_str = ', '.join(LABEL_NAMES)
        return (
            "Listen to this audio and identify the speaker's emotional tone. "
            f"Choose one from: {labels_str}. Answer with only one word."
        )

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        msgs = []
        msgs.append(dict(type='text', value=line['question']))
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        assert 'prediction' in data, 'eval_file must contain a prediction column'
        assert 'answer' in data, 'eval_file must contain an answer column'

        y_true = []
        y_pred = []

        for _, row in data.iterrows():
            gt = row['answer']
            pred_raw = str(row['prediction'])

            pred_id = self._parse_prediction(pred_raw)

            y_true.append(int(gt))
            y_pred.append(pred_id)

        y_true = np.array(y_true, dtype=int)
        y_pred = np.array(y_pred, dtype=int)

        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(8)), zero_division=0)
        macro_f1 = float(np.mean(per_class_f1))
        accuracy = float(np.mean(y_true == y_pred)) * 100

        results = {'macro_f1': round(macro_f1 * 100, 2), 'accuracy': round(accuracy, 2)}

        for i, name in enumerate(LABEL_NAMES):
            results[f'f1_{name}'] = round(float(per_class_f1[i]) * 100, 2)

        detailed_file = get_intermediate_file_path(eval_file, '_detailed', 'xlsx')
        dump(data, detailed_file)

        score_df = pd.DataFrame([results])
        score_file = get_intermediate_file_path(eval_file, '_score', 'csv')
        dump(score_df, score_file)

        return score_df

    def _parse_prediction(self, pred_text):
        pred_lower = pred_text.strip().lower()

        for idx, name in enumerate(LABEL_NAMES):
            if name in pred_lower:
                return idx

        try:
            val = int(pred_text.strip())
            if 0 <= val <= 7:
                return val
        except ValueError:
            pass

        return 0
