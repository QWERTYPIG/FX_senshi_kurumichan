"""Startup freshness checks use remote snapshots and finish before model work."""
from datetime import datetime
import unittest
from unittest.mock import Mock, patch

import test_manager
from finmind_us import DEFAULT_SYMBOLS, data_hash, save_json
from manager.core import Manager


class StartupSyncTests(unittest.TestCase):
    setUp = test_manager.ManagerTests.setUp
    add_model = test_manager.ManagerTests.add_model
    archive = test_manager.ManagerTests.archive
    request = test_manager.ManagerTests.request

    def remote_archive(self):
        return self.archive('remote.zip', 'date,etl:adj_open,etl:adj_close\n2026-11-06,100,110\n')

    def downloader(self, archive):
        def download(destination):
            destination.write_bytes(archive.read_bytes())
        return download

    def us_sync(self, directory, *, max_requests):
        self.assertIsNone(max_requests, 'Startup must finish every configured symbol')
        directory.mkdir(exist_ok=True)
        if not (directory / 'config.json').exists():
            save_json(directory / 'config.json', {'symbols': DEFAULT_SYMBOLS, 'start_date':'2022-01-01'})
        (directory / 'prices').mkdir(exist_ok=True)
        (directory / 'prices/AAPL.csv').write_text('date,Close\n2026-11-20,10\n')
        return {'pending':False, 'errors':{}, 'symbols':1, 'requests':1, 'dataHash':data_hash(directory)}

    def test_startup_initializes_us_history_and_trains_after_both_sources_are_current(self):
        self.add_model('sample')
        remote = self.remote_archive()
        with patch.object(self.m, 'fetch_state'), \
                patch('downloads.download_data', side_effect=self.downloader(remote)), \
                patch('finmind_us.sync_data', side_effect=self.us_sync):
            self.m.startup_refresh()
        self.assertEqual(self.m.state['startupSync']['status'], 'ready')
        self.assertEqual(self.m.state['runs'][-1]['status'], 'done')
        self.assertTrue(self.m.state['runs'][-1]['trained'])
        self.assertEqual(self.m.state['runs'][-1]['dataHash'], self.m.state['dataHash'])
        self.assertTrue((self.root / 'us_data/config.json').exists())

    def test_up_to_date_startup_checks_sources_without_retraining_successful_model(self):
        self.add_model('sample')
        remote = self.remote_archive()
        with patch.object(self.m, 'fetch_state'), \
                patch('downloads.download_data', side_effect=self.downloader(remote)) as fetch, \
                patch('finmind_us.sync_data', side_effect=self.us_sync):
            self.m.startup_refresh()
            before = self.m.state['dataHash']
            self.m.startup_refresh()
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(len(self.m.state['runs']), 1)
        self.assertEqual(self.m.state['dataHash'], before)
        self.assertEqual(self.m.state['startupSync']['status'], 'ready')

    def test_partial_us_download_keeps_startup_pending_and_retries_without_prediction(self):
        self.add_model('sample')
        remote = self.remote_archive()
        with patch.object(self.m, 'fetch_state'), \
                patch('downloads.download_data', side_effect=self.downloader(remote)), \
                patch('finmind_us.sync_data', return_value={'pending':True, 'errors':{}, 'requests':25}):
            with self.assertRaisesRegex(RuntimeError, '尚未更新完整'):
                self.m.startup_refresh()
        self.assertEqual(self.m.state['startupSync']['status'], 'error')
        self.assertEqual(self.m.state['runs'], [])
        with patch.object(self.m, 'fetch_state'), \
                patch('downloads.download_data', side_effect=self.downloader(remote)), \
                patch('finmind_us.sync_data', side_effect=self.us_sync):
            self.m.startup_refresh()
        self.assertEqual(self.m.state['startupSync']['status'], 'ready')
        self.assertEqual(len(self.m.state['runs']), 1)

    def test_download_failure_does_not_claim_current_data_or_run_models(self):
        self.add_model('sample')
        with patch.object(self.m, 'fetch_state'), \
                patch('downloads.download_data', side_effect=ConnectionError('offline')):
            with self.assertRaises(ConnectionError):
                self.m.startup_refresh()
        self.assertEqual(self.m.state['startupSync']['status'], 'error')
        self.assertIn('offline', self.m.state['startupSync']['error'])
        self.assertEqual(self.m.state['runs'], [])

    def test_normal_start_enqueues_startup_before_workers_or_submissions(self):
        with patch('manager.core.threading.Thread') as thread:
            self.m.start()
        self.assertEqual(self.m.tasks.get_nowait()[1], 'startup')
        self.assertEqual(self.m.state['startupSync']['status'], 'checking')
        self.assertEqual(thread.call_count, 3)
        with patch.object(self.m, 'fetch_state') as fetch:
            with self.assertRaisesRegex(ValueError, '啟動資料檢查'):
                self.m.submit_selected()
            fetch.assert_not_called()

    def test_scheduler_retries_failed_startup_at_any_hour_without_extra_update_jobs(self):
        self.m.state['startupSync'] = {'status':'error','error':'offline'}
        self.m._next_startup_retry = 0
        with patch('manager.core.time.monotonic', return_value=1000), \
                patch.object(self.m.stop, 'wait', side_effect=[False, True]):
            self.m.scheduler()
        self.assertEqual(self.m.pending, {'startup:'})
        self.assertTrue(self.m.submit_tasks.empty())

    def test_manual_refresh_can_retry_a_failed_startup(self):
        self.m.state['startupSync'] = {'status':'error','error':'offline'}
        self.m.enqueue('refresh')
        with patch.object(self.m, 'startup_refresh', side_effect=lambda: self.m.stop.set()) as startup:
            self.m.worker()
        startup.assert_called_once()


if __name__ == '__main__':
    unittest.main()
