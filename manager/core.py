import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import signal
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from .blending import BLEND_NAME, BLEND_MEMBERS, DEFAULT_TIE_BREAK_MODEL

ROOT = Path(__file__).resolve().parents[1]
TAIPEI = ZoneInfo('Asia/Taipei')
sys.path.insert(0, str(ROOT / 'script'))


class PredictionNotReady(ValueError):
    """The batch must wait for a queued prediction."""


def now():
    return datetime.now(TAIPEI).isoformat(timespec='seconds')


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def unpack(archive, destination):
    """Validate before extracting; compare member contents, not ZIP timestamps."""
    with zipfile.ZipFile(archive) as z:
        members = sorted((i for i in z.infolist() if not i.is_dir()), key=lambda i: i.filename)
        digest = hashlib.sha256()
        for item in members:
            path = Path(item.filename)
            if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] != 'data':
                raise ValueError(f'Unsafe archive path: {item.filename}')
            digest.update(item.filename.encode())
            digest.update(z.read(item))
        if not any(item.filename.startswith('data/market/') and item.filename.endswith('.csv')
                   for item in members):
            raise ValueError('Archive has no data/market CSV files')
        # Confirm the existing tree matches the official snapshot before replacing it.
        if destination.is_dir() and not destination.is_symlink():
            paths = sorted(p for p in destination.rglob('*') if p.is_file() or p.is_symlink())
            if not any(p.is_symlink() for p in paths):
                existing = hashlib.sha256()
                for path in paths:
                    existing.update(('data/' + path.relative_to(destination).as_posix()).encode())
                    existing.update(path.read_bytes())
                if existing.hexdigest() == digest.hexdigest():
                    return digest.hexdigest()
        # Build a fresh tree, so files removed upstream do not linger.
        staging = destination.parent / 'extracting'
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        z.extractall(staging)
        if not (staging / 'data' / 'market').is_dir():
            raise ValueError('Archive has no data/market directory')
        old = destination.with_name('previous_data')
        if old.exists():
            shutil.rmtree(old)
        if destination.exists():
            destination.rename(old)
        (staging / 'data').rename(destination)
        shutil.rmtree(staging)
        if old.exists():
            shutil.rmtree(old)
        return digest.hexdigest()


def returns(data):
    result = {}
    for path in sorted((data / 'market').glob('*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                try:
                    opening, close = float(row['etl:adj_open']), float(row['etl:adj_close'])
                    if opening > 0 and math.isfinite(opening) and math.isfinite(close):
                        result[(path.stem, row['date'])] = (close - opening) / opening
                except (KeyError, ValueError, TypeError):
                    continue
    return result


def score_prediction(payload, realized, created_at):
    """Only publish complete daily scores; separate retrospective from pre-deadline runs."""
    scores = []
    for col, date in enumerate(payload['dates']):
        values = []
        for stock, row in zip(payload['stockIds'], payload['predictions']):
            value = realized.get((stock, date))
            if value is None or row[col] is None:
                break
            values.append((2 * row[col] - 1) * value)
        if len(values) == len(payload['stockIds']):
            cutoff = datetime.fromisoformat(date + 'T09:00:00').replace(tzinfo=TAIPEI)
            scores.append({'date': date, 'score': sum(values) / len(values),
                           'count': len(values), 'prospective': datetime.fromisoformat(created_at) < cutoff})
    return scores


class Manager:
    def __init__(self, root=ROOT, state_interval=300, command_timeout=7200):
        self.root = Path(root)
        self.store = self.root / 'manager_data'
        self.store.mkdir(exist_ok=True)
        (self.store / 'runs').mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.tasks = queue.Queue(maxsize=32)
        self.submit_tasks = queue.Queue(maxsize=8)
        self.submission_lock = threading.Lock()
        from auth import CompetitionSession
        self.competition_session = CompetitionSession()
        self.stop = threading.Event()
        self.state_interval = state_interval
        self.command_timeout = command_timeout
        self.path = self.store / 'manager.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            'selected': None, 'autoSubmit': False, 'dataHash': None, 'runs': [],
            'models': {}, 'events': [], 'competition': None, 'rawState': {},
            'submissions': [], 'lastCheck': None, 'lastStateCheck': None,
        }
        self.state.setdefault('submissionBatches', {})
        self.state.setdefault('competitionDataHash', self.state['dataHash'])
        self.state.setdefault('uniformBlending', {'tieBreakModel': DEFAULT_TIE_BREAK_MODEL})
        # Interrupted runs must be retried instead of remaining permanently 'running'.
        for record in self.state['runs']:
            if record['status'] == 'running':
                record.update(status='failed', error='Manager 在執行期間停止，請重新執行')
                self.state['models'][record['model']] = {
                    'status': 'failed', 'run': record['id'], 'error': record['error']}
        self.save()
        self.busy = None
        self.submission_busy = None
        self.pending = set()

    def save(self):
        with self.lock:
            atomic_json(self.path, self.state)

    def event(self, message, *, submission=False):
        with self.lock:
            event = {'at': now(), 'message': message}
            if submission:
                event['submission'] = True
            self.state['events'] = ([event] + self.state['events'])[:100]
            self.save()

    def discover(self):
        paths = sorted((self.root / 'model').glob('*/usage.txt'),
                       key=lambda p: (p.parent.name == BLEND_NAME, p.parent.name))
        return {p.parent.name: p for p in paths
                if not p.parent.is_symlink() and p.parent.name not in {'manager_data', 'data', '.venv'}}

    def snapshot(self):
        with self.lock:
            result = copy.deepcopy(self.state)
            result.pop('rawState', None)
            result['availableModels'] = list(self.discover())
            result['busy'] = self.submission_busy or self.busy
            result['pending'] = sorted(self.pending)
            result['schedule'] = ['05:10', '22:10']
            result['submissionTime'] = '08:30'
            result['uniformBlending']['members'] = list(BLEND_MEMBERS)
            batch = self.state['submissionBatches'].get(datetime.now(TAIPEI).date().isoformat())
            if batch is not None:
                result['submissionOrder'] = batch['order']
            else:
                selected = self.state['selected']
                result['submissionOrder'] = [name for name in self.discover() if name != selected]
                if selected is not None:
                    result['submissionOrder'].append(selected)
            return result

    def enqueue(self, action, model=None):
        if model is not None and model not in self.discover():
            raise ValueError('Unknown model')
        key = action + ':' + (model or '')
        with self.lock:
            if key in self.pending:
                return False
            tasks = self.submit_tasks if action in {'submit', 'scheduled-submit'} else self.tasks
            tasks.put_nowait((key, action, model))
            self.pending.add(key)
        return True

    def configure(self, selected=None, auto=None, tie_break_model=None):
        with self.lock:
            if selected is not None and selected not in self.discover():
                raise ValueError('Unknown model')
            if auto is not None and not isinstance(auto, bool):
                raise ValueError('autoSubmit must be boolean')
            if tie_break_model is not None and tie_break_model not in BLEND_MEMBERS:
                raise ValueError('平票模型必須是四個投票模型之一')
            if selected is not None:
                self.state['selected'] = selected
            if auto is not None:
                self.state['autoSubmit'] = auto
            changed = (tie_break_model is not None
                       and tie_break_model != self.state['uniformBlending']['tieBreakModel'])
            if changed:
                self.state['uniformBlending']['tieBreakModel'] = tie_break_model
            self.save()
            if changed and BLEND_NAME in self.discover():
                self.enqueue('predict', BLEND_NAME)

    def blending_spec(self):
        with self.lock:
            members = {}
            for name in BLEND_MEMBERS:
                record = next((r for r in reversed(self.state['runs']) if r['model'] == name), None)
                if not record or record['status'] != 'done':
                    raise ValueError(f'Uniform blending 需要 {name} 的最新成功預測')
                if record['dataHash'] != self.state['dataHash']:
                    raise ValueError(f'Uniform blending 的 {name} 使用舊資料，請先重新訓練與預測')
                members[name] = {'run': record['id'],
                                 'path': str(self.store / 'runs' / record['id'] / 'prediction.csv')}
            return {'tieBreakModel': self.state['uniformBlending']['tieBreakModel'], 'members': members}

    def blending_is_current(self, record):
        if not record or record['status'] != 'done':
            return False
        try:
            return record.get('blending') == self.blending_spec()
        except ValueError:
            return False

    def fetch_state(self):
        from state import fetch_state, summarize
        raw = fetch_state(self.competition_session)
        compact = summarize(raw)
        with self.lock:
            self.state.update(rawState=raw, competition=compact, lastStateCheck=now())
            self.sync_official_scores(raw)
            self.save()
        self.event('比賽資訊已更新')

    def sync_official_scores(self, raw):
        """Match unique filenames across active and archived official submissions."""
        records = [r for field in ('mySubmissions', 'submissionHistory')
                   for r in (raw.get(field) or []) if r.get('phase') == 2]
        with self.lock:
            for entry in self.state['submissions']:
                filename = entry.get('fileName')
                if not filename:
                    continue
                matches = [r for r in records if r.get('fileName') == filename
                           and r.get('tradingDate') == entry.get('tradingDate')]
                if len(matches) != 1:
                    continue
                official = matches[0]
                entry.update(status='sent', officialId=official.get('id'),
                             officialSubmittedAt=official.get('submittedAt'),
                             officialScore=official.get('score'), scoreCheckedAt=now())
                entry.pop('error', None)

    def startup_refresh(self):
        with self.lock:
            self.state['startupSync'] = {'status': 'checking', 'startedAt': now()}
            self.save()
        self.event('啟動檢查：正在確認比賽與美股資料的最新可用版本')
        try:
            self.refresh(startup=True)
        except Exception as exc:
            with self.lock:
                self.state['startupSync'].update(status='error', error=str(exc), checkedAt=now())
                self.save()
            self._next_startup_retry = time.monotonic() + 600
            self.event(f'啟動資料檢查未完成：{exc}，稍後自動重試')
            raise
        with self.lock:
            self.state['startupSync'].update(status='ready', checkedAt=now(),
                                             dataHash=self.state['dataHash'])
            self.save()
        self.event('啟動檢查完成：資料已同步至來源目前可提供的版本')

    def refresh(self, startup=False):
        from downloads import download_data
        try:
            self.fetch_state()
        except Exception as exc:
            self.event(f'比賽資訊更新失敗：{exc}')
        archive = self.store / 'data.zip'
        download_data(archive)
        digest = unpack(archive, self.root / 'data')
        us_result = self.sync_us_prices(initialize=startup, max_requests=None if startup else 25)
        if startup and us_result['pending']:
            errors = '; '.join(us_result.get('errors', {}).values())
            raise RuntimeError('美股資料尚未更新完整' + (f'：{errors}' if errors else '，已保存續傳進度'))
        changed = self.update_data_version(digest)
        with self.lock:
            self.state['lastCheck'] = now()
            if changed:
                self.state['dataUpdatedAt'] = now()
            self.save()
        self.rescore()
        self.predict_models(changed)
        self.event('資料已更新' if changed else '資料內容未變更')

    def sync_us_prices(self, initialize=False, max_requests=25):
        from finmind_us import sync_data
        directory = self.root / 'us_data'
        if not initialize and not (directory / 'config.json').exists():
            return
        try:
            result = sync_data(directory, max_requests=max_requests)
            with self.lock:
                self.state['usDataStatus'] = {**result, 'checkedAt': now()}
                if not result['pending']:
                    slot = datetime.now(TAIPEI).replace(hour=8, minute=10, second=0, microsecond=0)
                    if datetime.now(TAIPEI) >= slot:
                        self.state['lastUSSlot'] = slot.isoformat()
                self.save()
            self.event('美股資料分批更新中，稍後續傳' if result['pending'] else '美股資料同步完成')
            for symbol, error in result['errors'].items():
                self.event(f'美股 {symbol} 更新失敗：{error}')
            return result
        except Exception as exc:
            with self.lock:
                self.state['usDataStatus'] = {'error': str(exc), 'pending': True, 'checkedAt': now()}
                self.save()
            self.event(f'美股資料更新失敗：{exc}')
            return {'pending': True, 'errors': {'FinMind': str(exc)}}

    def update_data_version(self, competition_hash=None):
        from finmind_us import data_hash
        with self.lock:
            if competition_hash is not None:
                self.state['competitionDataHash'] = competition_hash
            base = self.state['competitionDataHash']
            directory = self.root / 'us_data'
            us_hash = data_hash(directory) if (directory / 'config.json').exists() else None
            digest = base
            if base is not None and us_hash is not None:
                digest = hashlib.sha256(f'{base}\0{us_hash}'.encode()).hexdigest()
            changed = digest != self.state['dataHash']
            self.state.update(dataHash=digest, usDataHash=us_hash)
            self.save()
            return changed

    def refresh_us(self):
        try:
            self.fetch_state()
        except Exception as exc:
            self.event(f'比賽資訊更新失敗：{exc}')
        self.sync_us_prices()
        changed = self.update_data_version()
        if changed:
            self.predict_models(changed=True)
        self.event('美股資料版本已更新' if changed else '美股資料內容未變更')

    def predict_models(self, changed=False):
        digest = self.state['dataHash']
        for name in self.discover():
            status = self.state['models'].get(name, {})
            # Also retry models that failed on an otherwise unchanged data revision.
            phase = (self.state.get('competition') or {}).get('phase2') or {}
            latest = next((r for r in reversed(self.state['runs']) if r['model'] == name), {})
            new_session = phase.get('isOpen') and latest.get('dates') != [phase.get('tradingDate')]
            blend_changed = name == BLEND_NAME and not self.blending_is_current(latest)
            if changed or new_session or status.get('dataHash') != digest or status.get('error') or blend_changed:
                try:
                    self.run_model(name, train=name != BLEND_NAME)
                except Exception as exc:
                    self.event(f'{name} 執行失敗：{exc}')

    def template(self):
        from submit import parse_csv
        sample = self.root / 'model' / 'all_down' / 'all_down.csv'
        base = parse_csv(sample)
        phase = (self.state.get('competition') or {}).get('phase2') or {}
        path = self.store / 'template.csv'
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            if phase.get('tradingDate') and phase.get('isOpen'):
                writer.writerow(['id', phase['tradingDate']])
                writer.writerows([stock, 0] for stock in base['stockIds'])
            else:
                writer.writerow(['id', *base['dates']])
                writer.writerows([stock, *row] for stock, row in zip(base['stockIds'], base['predictions']))
        return path

    def command(self, command, cwd, env, log):
        # usage.txt is trusted local code, like running the model from a terminal.
        with log.open('a', encoding='utf-8') as output:
            process = subprocess.Popen(command, shell=True, cwd=cwd, env=env,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=self.command_timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise RuntimeError(f'指令超過 {self.command_timeout} 秒')
        if code:
            raise RuntimeError(f'指令結束碼 {code}，請查看執行紀錄')

    def run_model(self, name, train=False):
        from submit import parse_csv
        usage = self.discover()[name]
        lines = usage.read_text(encoding='utf-8').splitlines()
        run_id = datetime.now(TAIPEI).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
        folder = self.store / 'runs' / run_id
        folder.mkdir()
        started = now()
        record = {'id': run_id, 'model': name, 'createdAt': started, 'dataHash': self.state['dataHash'],
                  'trained': train, 'scores': [], 'error': None, 'status': 'running'}
        with self.lock:
            self.state['runs'].append(record)
            self.state['models'][name] = {'status': 'running', 'run': run_id}
            self.save()
        try:
            if len(lines) < 2 or not all(line.strip() for line in lines[:2]):
                raise ValueError('usage.txt 必須有兩行：預測指令、訓練指令')
            if name == BLEND_NAME and train:
                for member in BLEND_MEMBERS:
                    self.run_model(member, train=True)
            output = usage.parent / 'prediction.csv'
            env = os.environ.copy()
            env.update(MANAGER_ROOT=str(self.root), MANAGER_DATA_DIR=str(self.root / 'data'),
                       MANAGER_BASIC_DATA_DIR=str(self.root / 'basic_data'),
                       MANAGER_US_DATA_DIR=str(self.root / 'us_data'),
                       MANAGER_OUTPUT=str(output), MANAGER_TEMPLATE=str(self.template()))
            if name == BLEND_NAME:
                spec = self.blending_spec()
                with self.lock:
                    record['blending'] = spec
                manifest = folder / 'blend_inputs.json'
                atomic_json(manifest, spec)
                env['MANAGER_BLEND_INPUTS'] = str(manifest)
            env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
            if train:
                self.command(lines[1], usage.parent, env, folder / 'run.log')
            before = output.stat() if output.exists() else None
            self.command(lines[0], usage.parent, env, folder / 'run.log')
            if not output.is_file():
                raise ValueError('模型未建立工作目錄中的 prediction.csv')
            after = output.stat()
            if before is not None and (before.st_ino, before.st_mtime_ns, before.st_ctime_ns, before.st_size) == (
                    after.st_ino, after.st_mtime_ns, after.st_ctime_ns, after.st_size):
                raise ValueError('模型未更新 prediction.csv，拒絕使用上次的預測')
            payload = parse_csv(output)
            base = parse_csv(self.root / 'model' / 'all_down' / 'all_down.csv')
            if payload['stockIds'] != base['stockIds'] or any(v is None for row in payload['predictions'] for v in row):
                raise ValueError('預測必須包含模板中依序排列的 50 支股票，且不可留白')
            for date in payload['dates']:
                datetime.strptime(date, '%Y-%m-%d')
            shutil.copyfile(output, folder / 'prediction.csv')
            # Timestamp AFTER generation, so training across a deadline cannot count as live.
            created_at = now()
            scores = score_prediction(payload, returns(self.root / 'data'), created_at)
            with self.lock:
                record.update(createdAt=created_at, status='done', scores=scores, dates=payload['dates'])
            self.event(f'{name} 預測完成')
        except Exception as exc:
            with self.lock:
                record.update(error=str(exc), status='failed')
            raise
        finally:
            with self.lock:
                self.state['models'][name] = {'status': record['status'], 'run': run_id,
                    'error': record['error'], 'dataHash': record['dataHash']}
                self.save()

    def rescore(self):
        from submit import parse_csv
        realized = returns(self.root / 'data')
        with self.lock:
            for record in self.state['runs']:
                if record['status'] == 'done':
                    record['scores'] = score_prediction(parse_csv(self.store / 'runs' / record['id'] / 'prediction.csv'),
                                                        realized, record['createdAt'])
            self.save()

    def submit_selected(self, dry_run=False, trading_date=None):
        # Manual submissions and the daily timer share a lock and deduplication.
        with self.submission_lock:
            return self._submit_selected(dry_run=dry_run, trading_date=trading_date)

    def queue_submission_prediction(self, model):
        with self.lock:
            if ('startup:' in self.pending or 'refresh:' in self.pending
                    or 'us-update:' in self.pending or f'train:{model}' in self.pending):
                return '資料同步或訓練正在處理，稍後再檢查預測'
            if self.enqueue('predict', model):
                return '已排入重新預測，完成後由排程重試'
            return '預測工作已排隊或執行中'

    def _submit_selected(self, dry_run=False, trading_date=None, model=None, batch_date=None,
                         repair_prediction=False, reserve_final=False):
        from auth import RequestNotAccepted
        from submit import parse_csv, submit
        with self.lock:
            startup = self.state.get('startupSync', {})
            if startup.get('status') in {'checking', 'error'}:
                raise ValueError('啟動資料檢查尚未完成，請查看執行動態' +
                                 (f'：{startup["error"]}' if startup.get('error') else ''))
        # Recheck the active session and quota immediately before a real upload.
        self.fetch_state()
        with self.lock:
            phase = copy.deepcopy(self.state['competition']['phase2'])
            existing = next((s for s in reversed(self.state['submissions'])
                             if batch_date is not None and s.get('batchDate') == batch_date
                             and s['model'] == model), None)
        if existing is not None and not dry_run:
            return existing['status']
        if phase.get('canSubmit') is not True:
            if not phase.get('isOpen'):
                raise ValueError('官方 Phase 2 場次目前未開放' +
                                 (f'，截止時間 {phase["deadline"]}' if phase.get('deadline') else ''))
            if phase.get('remaining') == 0:
                raise ValueError('目前 Phase 2 場次的提交額度已用完')
            raise ValueError('官方 API 未提供可確認的 Phase 2 提交額度')
        if reserve_final and phase.get('remaining') == 1:
            raise ValueError('剩餘額度僅一次，保留給最後的選定模型')
        if trading_date is not None and phase.get('tradingDate') != trading_date:
            raise ValueError('08:30 排程僅提交今天的場次，官方目前場次日期不符')
        with self.lock:
            name = model if model is not None else self.state['selected']
            latest = copy.deepcopy(next((r for r in reversed(self.state['runs']) if r['model'] == name), None))
            data_hash = self.state['dataHash']
        if name is None:
            raise ValueError('請先選擇提交模型')
        if not latest or latest['status'] != 'done':
            error = latest.get('error') if latest else None
            recovery = ''
            if repair_prediction:
                recovery = '，' + self.queue_submission_prediction(name)
            if batch_date is not None and (not latest or latest['status'] == 'running'):
                raise PredictionNotReady(f'{name} 尚未完成預測，' + self.queue_submission_prediction(name))
            raise ValueError(f'{name} 沒有成功的最新預測' + (f'，{error}' if error else '') + recovery)
        if name == BLEND_NAME and not self.blending_is_current(latest):
            recovery = self.queue_submission_prediction(name)
            raise PredictionNotReady('Uniform blending 的來源預測或平票設定已更新，' + recovery)
        if latest['dataHash'] != data_hash:
            if trading_date is not None and (not dry_run or repair_prediction):
                raise PredictionNotReady('模型預測使用舊資料，' + self.queue_submission_prediction(name))
            raise ValueError('模型預測使用舊資料，請先重新產生預測')
        path = self.store / 'runs' / latest['id'] / 'prediction.csv'
        payload = parse_csv(path)
        if payload['dates'] != [phase['tradingDate']]:
            recovery = '請先產生該場次的單日預測'
            if trading_date is not None and (not dry_run or repair_prediction):
                recovery = self.queue_submission_prediction(name)
                raise PredictionNotReady(f'{name} 預測日期不符，{recovery}')
            raise ValueError(f'官方場次為 {phase["tradingDate"]}，'
                             f'{name} 的預測從 {payload["dates"][0]} 起有 {len(payload["dates"])} 個日期欄，'
                             f'{recovery}')
        content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        key = phase['tradingDate'] + ':' + name + ':' + content_hash
        if batch_date is not None:
            previous = next((s for s in reversed(self.state['submissions'])
                             if s.get('batchDate') == batch_date and s['model'] == name), None)
        else:
            legacy_key = phase['tradingDate'] + ':' + content_hash
            previous = next((s for s in reversed(self.state['submissions'])
                             if s['model'] == name and s['key'] in (key, legacy_key)), None)
        if dry_run:
            return {'status': 'dry-run', 'wouldSubmit': previous is None, 'model': name,
                    'tradingDate': phase['tradingDate'], 'file': str(path),
                    'stocks': len(payload['stockIds']), 'dates': payload['dates'],
                    'previousStatus': previous['status'] if previous else None,
                    'submissionTime': '08:30', 'timezone': 'Asia/Taipei'}
        if previous:
            if previous['status'] == 'sent':
                self.event('相同日期與預測已有成功提交紀錄', submission=True)
            else:
                self.event('相同預測的提交結果未確認，請核對官方 Submission Status', submission=True)
            return previous['status']
        # Save intent first: ambiguous network failure must not trigger automatic duplicates.
        token = uuid.uuid4().hex
        entry = {'key': key, 'at': now(), 'model': name, 'run': latest['id'], 'status': 'sending',
                 'tradingDate': phase['tradingDate'], 'batchDate': batch_date,
                 'fileName': f'manager-{token}.csv', 'officialScore': None}
        with self.lock:
            self.state['submissions'].append(entry)
            self.save()
        try:
            receipt = submit(path, 2, dry_run=False, client=self.competition_session,
                             file_name=entry['fileName'], note=f'model={name}; run={latest["id"]}')
            with self.lock:
                entry['status'] = 'sent'
                if isinstance(receipt, dict):
                    entry['receipt'] = receipt
            self.event(f'{name} 已提交 {phase["tradingDate"]}', submission=True)
        except RequestNotAccepted:
            # The server did not accept this upload. Release its reservation.
            with self.lock:
                self.state['submissions'].remove(entry)
            raise
        except Exception as exc:
            with self.lock:
                entry.update(status='uncertain', error=str(exc))
            self.event('提交結果未確認，請至官方網站檢查紀錄；不會自動重送')
            raise
        finally:
            self.save()
        return entry['status']

    def scheduled_submission_due(self, current):
        current = current.astimezone(TAIPEI)
        start = current.replace(hour=8, minute=30, second=0, microsecond=0)
        deadline = current.replace(hour=9, minute=0, second=0, microsecond=0)
        with self.lock:
            return (self.state['autoSubmit'] and self.state['selected'] is not None
                    and start <= current < deadline
                    and self.state.get('lastScheduledSubmissionDate') != current.date().isoformat())

    def queue_scheduled_submission(self, current):
        current = current.astimezone(TAIPEI)
        if not self.scheduled_submission_due(current):
            return False
        if current < getattr(self, '_next_scheduled_attempt', current):
            return False
        if self.enqueue('scheduled-submit'):
            self._next_scheduled_attempt = current + timedelta(minutes=1)
            self.event('08:30 自動提交已排入佇列')
            return True
        return False

    def scheduled_submit(self, current=None):
        from submit import SubmissionRejected
        current = (current or datetime.now(TAIPEI)).astimezone(TAIPEI)
        if not self.scheduled_submission_due(current):
            return
        date = current.date().isoformat()
        # Hold the same lock as manual uploads for the whole batch.
        with self.submission_lock:
            with self.lock:
                batch = self.state['submissionBatches'].get(date)
                if batch is None:
                    selected = self.state['selected']
                    order = [name for name in self.discover() if name != selected] + [selected]
                    batch = {'selected': selected, 'order': order, 'completed': [],
                             'skipped': {}, 'status': 'pending', 'createdAt': now()}
                    self.state['submissionBatches'][date] = batch
                    self.save()
            selected = batch['selected']
            try:
                # Prepare the final model before allowing other models to replace the official current entry.
                with self.lock:
                    final_sent = any(s.get('batchDate') == date and s['model'] == selected
                                     and s['status'] == 'sent' for s in self.state['submissions'])
                if not final_sent:
                    self._submit_selected(dry_run=True, trading_date=date, model=selected,
                                          batch_date=date, repair_prediction=True)
                for name in batch['order']:
                    if name in batch['completed'] or name in batch['skipped']:
                        continue
                    with self.lock:
                        enabled = self.state['autoSubmit']
                    if not enabled:
                        raise ValueError('自動提交已關閉，批次暫停')
                    try:
                        status = self._submit_selected(trading_date=date, model=name, batch_date=date,
                                                       reserve_final=name != selected,
                                                       repair_prediction=name == selected)
                    except PredictionNotReady:
                        raise
                    except (ValueError, SubmissionRejected) as exc:
                        if name == selected:
                            raise
                        with self.lock:
                            batch['skipped'][name] = str(exc)
                            self.save()
                        self.event(f'批次略過 {name}：{exc}', submission=True)
                        continue
                    if status != 'sent':
                        raise RuntimeError(f'{name} 的提交結果未確認，等待官方紀錄後繼續批次')
                    with self.lock:
                        batch['completed'].append(name)
                        self.save()
                with self.lock:
                    batch.update(status='complete', completedAt=now())
                    batch.pop('error', None)
                    self.state['lastScheduledSubmissionDate'] = date
                    self.save()
                self.event(f'08:30 批次完成：{date}，{selected} 最後提交', submission=True)
            except Exception as exc:
                with self.lock:
                    batch.update(status='pending', error=str(exc))
                    self.save()
                raise

    def worker(self, tasks=None):
        tasks = self.tasks if tasks is None else tasks
        is_submission = tasks is self.submit_tasks
        while not self.stop.is_set():
            try:
                key, action, name = tasks.get(timeout=1)
            except queue.Empty:
                continue
            with self.lock:
                if is_submission:
                    self.submission_busy = key
                else:
                    self.busy = key
            try:
                if action == 'startup':
                    self.startup_refresh()
                elif action == 'refresh':
                    if self.state.get('startupSync', {}).get('status') in {'checking', 'error'}:
                        self.startup_refresh()
                    else:
                        self.refresh()
                elif action == 'us-update':
                    self.refresh_us()
                elif action == 'state':
                    self.fetch_state()
                elif action in {'train', 'predict'}:
                    self.run_model(name, train=action == 'train')
                elif action == 'scheduled-submit':
                    self.scheduled_submit()
                elif action == 'submit':
                    self.submit_selected()
            except Exception as exc:
                label = {'submit': '手動提交', 'scheduled-submit': '08:30 自動提交'}.get(action, key)
                self.event(f'{label}失敗：{exc}', submission=is_submission)
            finally:
                with self.lock:
                    if is_submission:
                        self.submission_busy = None
                    else:
                        self.busy = None
                    self.pending.discard(key)
                tasks.task_done()
                if action in {'train', 'predict'} and BLEND_NAME in self.discover():
                    if name in BLEND_MEMBERS:
                        self.enqueue('predict', BLEND_NAME)
                    elif name == BLEND_NAME:
                        latest = next((r for r in reversed(self.state['runs']) if r['model'] == BLEND_NAME), None)
                        if latest and latest['status'] == 'done' and not self.blending_is_current(latest):
                            self.enqueue('predict', BLEND_NAME)

    def scheduler(self):
        next_state = time.monotonic() + self.state_interval
        while not self.stop.wait(15):
            if self.state.get('startupSync', {}).get('status') in {'checking', 'error'}:
                if time.monotonic() >= getattr(self, '_next_startup_retry', 0):
                    try:
                        if self.enqueue('startup'):
                            self._next_startup_retry = time.monotonic() + 600
                    except queue.Full:
                        self.event('啟動資料檢查佇列已滿，稍後重試')
                continue
            current = datetime.now(TAIPEI)
            us_slot = current.replace(hour=8, minute=10, second=0, microsecond=0)
            if ((self.root / 'us_data' / 'config.json').exists()
                    and current >= us_slot and self.state.get('lastUSSlot') != us_slot.isoformat()
                    and time.monotonic() >= getattr(self, '_next_us_retry', 0)):
                try:
                    if self.enqueue('us-update'):
                        self._next_us_retry = time.monotonic() + 600
                except queue.Full:
                    self.event('美股更新佇列已滿，稍後重試')
            try:
                self.queue_scheduled_submission(current)
            except queue.Full:
                self.event('自動提交佇列已滿，稍後重試')
            # Persist scheduled slots, including a same-day catch-up after a restart.
            slots = [current.replace(hour=h, minute=10, second=0, microsecond=0) for h in (5, 22)]
            slot = max((s for s in slots if s <= current), default=None)
            if slot and self.state.get('lastSlot') != slot.isoformat():
                if self.enqueue('refresh'):
                    with self.lock:
                        self.state['lastSlot'] = slot.isoformat()
                        self.save()
            # Failed network/data refreshes get another attempt after ten minutes.
            last = self.state.get('lastCheck')
            stale = not last or datetime.fromisoformat(last) < (slot or current - timedelta(days=1))
            if stale and time.monotonic() >= getattr(self, '_retry', 0):
                self.enqueue('refresh')
                self._retry = time.monotonic() + 600
            if time.monotonic() >= next_state:
                self.enqueue('state')
                next_state = time.monotonic() + self.state_interval

    def start(self):
        with self.lock:
            self.state['startupSync'] = {'status': 'checking', 'startedAt': now()}
            self.save()
        self.enqueue('startup')
        self._next_startup_retry = time.monotonic() + 600
        for target in (self.worker, self.scheduler):
            threading.Thread(target=target, daemon=True).start()
        threading.Thread(target=self.worker, args=(self.submit_tasks,), daemon=True).start()
