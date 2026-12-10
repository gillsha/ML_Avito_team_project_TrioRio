"""Regression tests for the final verification layer. No dataset or GPU needed."""
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
from evidence import check_file


class InferenceChecks(unittest.TestCase):
    def setUp(self):
        self.settings = run.read(run.HERE / 'study_settings.json')

    def test_unchanged_settings(self):
        run.validate_settings(self.settings, self.settings.copy())

    def test_replay_rejects_changed_run(self):
        for key, value in [('revision', 'wrong'), ('sampler_temperature', 0.5),
                           ('model_files_sha256', {}), ('thinking', True), ('pilot_users', 3),
                           ('prompts_sha256', 'wrong'), ('protocol_hash', 'wrong')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                run.validate_settings({**self.settings, key: value})

    def test_replay_rejects_missing_setting(self):
        del self.settings['max_new_tokens']
        with self.assertRaisesRegex(ValueError, 'max_new_tokens'):
            run.validate_settings(self.settings)

    def test_runtime_may_differ_only_for_offline_scoring(self):
        remote = dict(self.settings, hardware='another chip')
        run.validate_settings(remote)
        with self.assertRaisesRegex(ValueError, 'hardware'):
            run.validate_settings(remote, self.settings)

    def test_timing_file_cannot_bypass_live_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(outputs=Path(tmp), model_dir=Path(tmp) / 'model')
            timing = args.outputs / 'pair/inference/timing.json'
            timing.parent.mkdir(parents=True)
            timing.write_text('{}')
            with patch.object(run, 'prepare'), patch.object(run.subprocess, 'run') as launch, \
                    patch.object(run, 'verify_pair', side_effect=ValueError('mismatch')) as verify, \
                    patch.dict('sys.modules', {'rank_a08': None, 'ranker': None}):
                # Run verification before importing the optional inference modules.
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    run.run_all(args, 'test chip')
                verify.assert_called_once_with(args, 'test chip')
                launch.assert_not_called()


class SubmissionChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'predictions.csv'
        self.users = [f'{i:04d}' for i in range(1000)]
        order = [f'asset-{i}' for i in range(10)]
        self.truth = {u: {order[0]} if i < 149 else set() for i, u in enumerate(self.users)}
        self.responses = [dict(user_id=u, variant='original', ranked_ids=order.copy()) for u in self.users]
        with self.path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
            writer.writerows(('original', uid, rank, asset) for uid in self.users
                             for rank, asset in enumerate(order, 1))
        self.report = dict(method='original', predictions_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                           metrics=dict(users=1000, nonempty_truth_users=149,
                                        ndcg_at_10=0.149, ndcg_at_10_nonempty=1.0))

    def check(self):
        return check_file(self.path, self.report, self.users, self.truth, self.responses)

    def test_complete_submission(self):
        self.assertEqual(self.check(), [1.0] * 149 + [0.0] * 851)

    def test_swapped_nonbuyers_keep_scores_but_must_fail(self):
        self.responses[-1], self.responses[-2] = self.responses[-2], self.responses[-1]
        with self.assertRaisesRegex(ValueError, 'user_id'):
            self.check()

    def test_wrong_variant(self):
        self.responses[0]['variant'] = 'category'
        with self.assertRaisesRegex(ValueError, 'variant'):
            self.check()

    def test_duplicate_asset(self):
        self.responses[0]['ranked_ids'][1] = 'asset-0'
        with self.assertRaisesRegex(ValueError, 'distinct'):
            self.check()

    def test_trailing_row_even_with_matching_hash(self):
        with self.path.open('ab') as stream:
            stream.write(b'original,0999,11,extra\r\n')
        self.report['predictions_sha256'] = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'trailing'):
            self.check()


if __name__ == '__main__':
    unittest.main()
