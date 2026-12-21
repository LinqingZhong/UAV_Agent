"""Summarize finished AirSim toolbox rounds without counting missing reports as failures."""
import argparse
import json
import statistics
from pathlib import Path


def summarize(directory):
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    paths = sorted(directory.glob('round_*.json'))
    valid = passed = saved = expired = 0
    times = []
    for path in paths:
        row = json.loads(path.read_text())
        report = row.get('evaluator_report') or {}
        if not isinstance(report.get('success'), bool):
            continue
        valid += 1
        harness = row.get('harness') or {}
        saved += bool(harness.get('captures'))
        expired += harness.get('error') == 'mission deadline expired'
        if report['success']:
            passed += 1
            if row.get('sim_time_s') is not None:
                times.append(row['sim_time_s'])
    median = f'{statistics.median(times):.1f}' if times else '—'
    return [str(directory), len(paths), len(paths) - valid, f'{passed}/{valid}' if valid else '—', saved, expired, median]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    args = parser.parse_args()
    print('| 结果目录 | 已落盘轮数 | 无有效评测 | 评测通过/有效轮 | 程序存图轮数¹ | 程序超时轮数¹ | 成功轮用时中位数（仿真秒） |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for directory in args.directories:
        print('| ' + ' | '.join(map(str, summarize(directory))) + ' |')
    print('\n¹ 只统计有有效评测的轮次；未落盘的轮次不计入分母。')
