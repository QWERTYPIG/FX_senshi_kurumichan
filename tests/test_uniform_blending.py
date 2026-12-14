"""Uniform voting and manager dependency handling using temporary model artifacts."""
import csv
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import test_manager
from manager.blending import BLEND_MEMBERS, BLEND_NAME, blend_predictions
from manager.core import Manager, PredictionNotReady, ROOT
from script.submit import parse_csv


class UniformBlendingTests(unittest.TestCase):
    setUp = test_manager.ManagerTests.setUp
    add_model = test_manager.ManagerTests.add_model
    request = test_manager.ManagerTests.request

    def write_csv(self, path, values, dates=None, stocks=None):
        with path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', *(dates or ['2026-11-06'])])
            writer.writerows([stock, *row] for stock, row in zip(stocks or ['2330','2317'], values))

    def prepare_models(self):
        # Fake source models execute real commands but only copy the temporary template.
        for name in BLEND_MEMBERS:
            self.add_model(name)
            self.m.run_model(name)
        target = self.root / 'model' / BLEND_NAME
        target.mkdir()
        for name in ('usage.txt', 'predict.py'):
            shutil.copyfile(ROOT / 'model' / BLEND_NAME / name, target / name)

    def execute(self, name=BLEND_NAME, train=False):
        # The copied model script loads the real voting helper, with temporary inputs only.
        with patch.dict(os.environ, {'PYTHONPATH': os.pathsep.join([str(ROOT), str(ROOT / 'script')])}):
            self.m.run_model(name, train=train)
        return next(r for r in reversed(self.m.state['runs']) if r['model'] == name)

    def test_equal_votes_majorities_and_all_four_tie_choices(self):
        template = self.root / 'template.csv'
        dates = ['2026-11-06','2026-11-09','2026-11-10']
        self.write_csv(template, [[0,0,0],[0,0,0]], dates)
        values = {
            'ADAboost': [[1,1,0],[1,0,1]],
            'gru_sequence': [[1,0,0],[1,0,1]],
            'lightgbm_baseline': [[0,1,0],[1,1,1]],
            'logistic_regression': [[0,0,1],[0,1,1]],
        }
        spec = {'members':{}}
        for name in BLEND_MEMBERS:
            path = self.root / (name + '.csv')
            self.write_csv(path, values[name], dates)
            spec['members'][name] = {'path':str(path)}
        for tie in BLEND_MEMBERS:
            with self.subTest(tie=tie):
                spec['tieBreakModel'] = tie
                output = self.root / 'blend.csv'
                self.assertEqual(blend_predictions(spec, template, output), 3)
                result = parse_csv(output)
                self.assertEqual(result['dates'], dates)
                self.assertEqual(result['stockIds'], ['2330','2317'])
                self.assertEqual(result['predictions'],
                                 [[values[tie][0][0], values[tie][0][1], 0], [1,values[tie][1][1],1]])

    def test_source_missing_stale_or_failed_rejects_blending(self):
        self.prepare_models()
        for invalid in ['missing', 'stale', 'failed']:
            with self.subTest(invalid=invalid):
                latest = next(r for r in self.m.state['runs'] if r['model'] == 'gru_sequence')
                original = latest.copy()
                if invalid == 'missing':
                    self.m.state['runs'].remove(latest)
                elif invalid == 'stale':
                    latest['dataHash'] = 'old-data'
                else:
                    latest['status'] = 'failed'
                with self.assertRaises(ValueError):
                    self.execute()
                blend = next(r for r in reversed(self.m.state['runs']) if r['model'] == BLEND_NAME)
                self.assertEqual(blend['status'], 'failed')
                latest.update(original)
                if invalid == 'missing':
                    self.m.state['runs'].append(latest)

    def test_source_date_order_and_missing_values_are_validated(self):
        self.prepare_models()
        source = next(r for r in self.m.state['runs'] if r['model'] == 'ADAboost')
        path = self.m.store / 'runs' / source['id'] / 'prediction.csv'
        for values, dates, stocks in [([[0],[1]], ['2026-11-09'], None),
                                       ([[0],[1]], None, ['2317','2330']),
                                       ([[''],[1]], None, None)]:
            with self.subTest(dates=dates, stocks=stocks):
                self.write_csv(path, values, dates, stocks)
                with self.assertRaises(RuntimeError):
                    self.execute()

    def test_manager_predict_uses_archived_inputs_and_records_provenance(self):
        self.prepare_models()
        source = next(r for r in self.m.state['runs'] if r['model'] == 'lightgbm_baseline')
        self.write_csv(self.m.store / 'runs' / source['id'] / 'prediction.csv', [[1],[0]])
        source = next(r for r in self.m.state['runs'] if r['model'] == 'ADAboost')
        self.write_csv(self.m.store / 'runs' / source['id'] / 'prediction.csv', [[1],[1]])
        record = self.execute()
        self.assertTrue(self.m.blending_is_current(record))
        self.assertEqual(set(record['blending']['members']), set(BLEND_MEMBERS))
        self.assertEqual(record['blending']['tieBreakModel'], 'lightgbm_baseline')
        output = parse_csv(self.root / 'model/uniform_blending/prediction.csv')
        self.assertEqual(output['predictions'], [[1],[0]])
        self.assertTrue((self.m.store / 'runs' / record['id'] / 'blend_inputs.json').exists())

    def test_changing_tie_choice_persists_queues_rebuild_and_rejects_old_output(self):
        self.prepare_models()
        old = self.execute()
        self.assertIn(b'200 OK', self.request('POST', '/api/config',
                      json.dumps({'tieBreakModel':'ADAboost'}).encode()))
        self.assertIn('predict:uniform_blending', self.m.pending)
        self.assertFalse(self.m.blending_is_current(old))
        self.assertEqual(Manager(self.root).state['uniformBlending']['tieBreakModel'], 'ADAboost')
        with self.assertRaises(ValueError):
            self.m.configure(tie_break_model='all_down')
        self.m.configure(selected=BLEND_NAME)
        self.m.state['competition'] = {'phase2': {'canSubmit':True, 'tradingDate':'2026-11-06'}}
        with patch.object(self.m, 'fetch_state'), patch('submit.submit') as upload:
            with self.assertRaises(PredictionNotReady):
                self.m.submit_selected()
            upload.assert_not_called()
        fresh = self.execute()
        self.assertEqual(fresh['blending']['tieBreakModel'], 'ADAboost')
        self.assertTrue(self.m.blending_is_current(fresh))

    def test_sync_trains_each_source_once_then_blends(self):
        self.prepare_models()
        self.m.state['runs'].clear()
        self.m.state['models'].clear()
        with patch.dict(os.environ, {'PYTHONPATH': os.pathsep.join([str(ROOT), str(ROOT / 'script')])}):
            self.m.predict_models(changed=True)
        records = self.m.state['runs']
        self.assertEqual([r['model'] for r in records], [*sorted(BLEND_MEMBERS), BLEND_NAME])
        self.assertTrue(all(r['trained'] for r in records[:-1]))
        self.assertEqual(records[-1]['status'], 'done')
        self.assertFalse(records[-1]['trained'])
        count = len(records)
        self.m.predict_models()
        self.assertEqual(len(self.m.state['runs']), count)

    def test_blending_train_button_retrains_the_four_members(self):
        self.prepare_models()
        record = self.execute(train=True)
        for member in BLEND_MEMBERS:
            latest = next(r for r in reversed(self.m.state['runs']) if r['model'] == member)
            self.assertTrue(latest['trained'])
            self.assertEqual(record['blending']['members'][member]['run'], latest['id'])
        self.assertEqual(record['status'], 'done')

    def test_manual_member_prediction_automatically_rebuilds_blend(self):
        self.prepare_models()
        old = self.execute()
        original = self.m.run_model
        def run(name, train=False):
            original(name, train=train)
            if name == BLEND_NAME:
                self.m.stop.set()
        self.m.enqueue('predict', 'ADAboost')
        with patch.object(self.m, 'run_model', side_effect=run), \
                patch.dict(os.environ, {'PYTHONPATH': os.pathsep.join([str(ROOT), str(ROOT / 'script')])}):
            self.m.worker()
        latest = next(r for r in reversed(self.m.state['runs']) if r['model'] == BLEND_NAME)
        self.assertNotEqual(latest['id'], old['id'])
        self.assertTrue(self.m.blending_is_current(latest))

    def test_blend_can_be_selected_as_last_batch_submission(self):
        self.prepare_models()
        self.execute()
        self.m.configure(selected=BLEND_NAME, auto=True)
        self.m.state['competition'] = {'phase2':{'canSubmit':True,'isOpen':True,
                                                'remaining':10,'tradingDate':'2026-11-06'}}
        from datetime import datetime
        with patch.object(self.m, 'fetch_state'), patch('submit.submit') as upload:
            self.m.scheduled_submit(datetime.fromisoformat('2026-11-06T08:30:00+08:00'))
        order = [call.kwargs['note'].split(';')[0].removeprefix('model=') for call in upload.call_args_list]
        self.assertEqual(order[-1], BLEND_NAME)
        self.assertEqual(set(order[:-1]), set(BLEND_MEMBERS))


if __name__ == '__main__':
    unittest.main()
