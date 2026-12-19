#!/usr/bin/env python3
"""
单元测试 - 告警数据库的 SQLite 层

这层是告警落盘的地基：写进去的字段要能原样读回来，按摄像头/算法/时间筛出来
的条数要对得上，统计口径不能把昨天和前天的记录算进今天。之前没有任何测试。
"""

import os
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from alert_database import SQLiteDatabase, get_alert_db


def _db(tmp_path, name='alerts.db'):
    return get_alert_db(db_path=str(tmp_path / name))


def _insert_raw(db, when, camera='cam-1', algorithm_id=1, category='HELMET'):
    """按指定时间戳直插一条，用来构造「昨天」「100 天前」这类历史数据"""
    conn = db._get_conn()
    conn.execute(
        'INSERT INTO alerts (timestamp, datetime, algorithm_id, algorithm_name, '
        'category, camera_source, confidence, detected) VALUES (?, ?, ?, ?, ?, ?, ?, 1)',
        (when, datetime.fromtimestamp(when).strftime('%Y-%m-%d %H:%M:%S'),
         algorithm_id, '安全帽检测', category, camera, 0.8),
    )
    conn.commit()


def test_alert_round_trips_all_fields(tmp_path):
    db = _db(tmp_path)
    db.add_alert(algorithm_id=6, algorithm_name='火焰检测', category='FIRE',
                 camera_source='cam-3', confidence=0.93, bbox='1,2,3,4', extra_data='{"k":1}')

    rows = db.get_alerts(limit=10)

    assert len(rows) == 1
    row = rows[0]
    assert row['algorithm_id'] == 6
    assert row['type'] == '火焰检测'
    assert row['category'] == 'FIRE'
    assert row['location'] == 'cam-3'
    assert row['confidence'] == 0.93
    assert row['bbox'] == '1,2,3,4'
    assert row['extra_data'] == '{"k":1}'


def test_filters_narrow_to_matching_rows(tmp_path):
    db = _db(tmp_path)
    now = time.time()
    db.add_alert(1, '安全帽', 'HELMET', 'cam-1', 0.9)
    db.add_alert(6, '火焰检测', 'FIRE', 'cam-2', 0.7)
    db.add_alert(1, '安全帽', 'HELMET', 'cam-2', 0.5)

    assert len(db.get_alerts(camera_source='cam-2')) == 2
    assert len(db.get_alerts(algorithm_id=6)) == 1
    assert len(db.get_alerts(alert_type='face_recognition')) == 0
    assert len(db.get_alerts(start_time=now - 60, end_time=now + 60)) == 3
    assert len(db.get_alerts(end_time=now - 3600)) == 0

    today = datetime.now().strftime('%Y-%m-%d')
    assert len(db.get_alerts(date=today)) == 3
    _insert_raw(db, now - 86400)
    assert len(db.get_alerts(date=today)) == 3


def test_count_since_only_counts_later_rows(tmp_path):
    db = _db(tmp_path)
    now = time.time()
    _insert_raw(db, now - 7200)
    _insert_raw(db, now - 600)
    db.add_alert(1, '安全帽', 'HELMET', 'cam-1', 0.9)

    assert db.get_alert_count() == 3
    assert db.get_alert_count(since=now - 3600) == 2


def test_today_stats_ignores_yesterday(tmp_path):
    db = _db(tmp_path)
    _insert_raw(db, time.time() - 86400, category='FIRE')
    db.add_alert(1, '安全帽', 'HELMET', 'cam-1', 0.9)
    db.add_alert(1, '安全帽', 'HELMET', 'cam-1', 0.8)

    stats = db.get_today_stats()

    assert stats['todayAlerts'] == 2
    assert stats['byCategory'] == {'HELMET': 2}


def test_cleanup_drops_only_expired_rows(tmp_path):
    db = _db(tmp_path)
    now = time.time()
    _insert_raw(db, now - 100 * 86400)
    db.add_alert(1, '安全帽', 'HELMET', 'cam-1', 0.9)

    db.cleanup_old_records(days=90)

    rows = db.get_alerts(limit=10)
    assert len(rows) == 1
    assert rows[0]['timestamp'] > now - 90 * 86400


def test_summary_is_persisted(tmp_path):
    db = _db(tmp_path)
    when = time.time()

    assert db.add_alert_summary({'summary': '夜间巡检汇总', 'timestamp': when,
                                 'alert_count': 3, 'camera_sources': 'cam-1,cam-2'}) is True

    row = db._get_conn().execute(
        'SELECT summary, alert_count, camera_sources FROM alert_summaries'
    ).fetchone()
    assert row['summary'] == '夜间巡检汇总'
    assert row['alert_count'] == 3
    assert row['camera_sources'] == 'cam-1,cam-2'


def test_db_path_is_honoured_on_every_call(tmp_path):
    """同一进程里换路径要拿到另一个库，否则写进旧文件、查不到新库"""
    first = get_alert_db(db_path=str(tmp_path / 'first.db'))
    second = get_alert_db(db_path=str(tmp_path / 'second.db'))

    assert second.db_path.endswith('second.db')
    assert second is not first
    assert os.path.exists(str(tmp_path / 'second.db'))

    second.add_alert(1, '安全帽', 'HELMET', 'cam-1', 0.9)
    assert len(first.get_alerts()) == 0
    assert len(second.get_alerts()) == 1
    assert SQLiteDatabase(db_path=str(tmp_path / 'first.db')) is first
