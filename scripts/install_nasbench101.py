"""Download the official 108-epoch dataset and build the local SQLite index."""
import argparse
from base64 import b64decode
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
from urllib.request import urlretrieve

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_functions.nasbench101 import DEFAULT_INDEX


URL = 'https://storage.googleapis.com/nasbench/nasbench_only108.tfrecord'
SHA256 = '4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1'


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def model_metrics_type():
    # Only the fields we read from Google's nasbench/lib/model_metrics.proto.
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    schema = descriptor_pb2.FileDescriptorProto(name='nasbench_metrics.proto', package='nasbench', syntax='proto2')
    evaluation = schema.message_type.add(name='EvaluationData')
    for number, name in ((4, 'validation_accuracy'), (5, 'test_accuracy')):
        evaluation.field.add(name=name, number=number, type=1, label=1)
    model = schema.message_type.add(name='ModelMetrics')
    model.field.add(name='evaluation_data', number=1, type=11, label=3, type_name='.nasbench.EvaluationData')
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('nasbench.ModelMetrics'))


def records(path):
    # TFRecord framing includes two CRC fields. The official file is verified
    # against its published SHA-256 before parsing.
    with path.open('rb') as stream:
        while header := stream.read(12):
            if len(header) != 12:
                raise ValueError('Truncated NAS-Bench-101 record header')
            size = struct.unpack_from('<Q', header)[0]
            row = stream.read(size)
            if len(row) != size or len(stream.read(4)) != 4:
                raise ValueError('Truncated NAS-Bench-101 record')
            yield json.loads(row)


def build_index(source, target, sha256):
    metrics = model_metrics_type()
    partial = target.with_suffix('.building')
    with partial.open('xb'):
        pass
    try:
        with closing(sqlite3.connect(partial)) as db, db:
            db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID')
            db.execute('CREATE TABLE scores(digest TEXT PRIMARY KEY, validation REAL, test REAL, repeats INTEGER) WITHOUT ROWID')

            def results():
                for key, epochs, _, _, encoded in records(source):
                    if epochs != 108:
                        continue
                    final = metrics.FromString(b64decode(encoded)).evaluation_data[-1]
                    yield key, final.validation_accuracy, final.test_accuracy

            db.executemany('INSERT INTO scores VALUES (?, ?, ?, 1) ON CONFLICT(digest) DO UPDATE SET '
                           'validation=validation+excluded.validation,test=test+excluded.test,repeats=repeats+1',
                           results())
            count, lowest, highest = db.execute('SELECT COUNT(*), MIN(repeats), MAX(repeats) FROM scores').fetchone()
            if (count, lowest, highest) != (423624, 3, 3):
                raise ValueError(f'Unexpected NAS-Bench-101 table size or repeat counts: {count}, {lowest}, {highest}')
            db.execute('UPDATE scores SET validation=validation/repeats,test=test/repeats')
            db.executemany('INSERT INTO metadata VALUES (?,?)',
                           [('format', 'olco-nasbench101-v1'), ('sha256', sha256), ('dataset_url', URL)])
        partial.replace(target)
        return count
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--tfrecord', type=Path, help='Local copy of the official 108-epoch TFRecord')
    args = parser.parse_args()
    target = args.out.resolve()
    if target.is_file():
        from benchmark_functions.nasbench101 import NASBench101
        NASBench101(target)
        print(f'NASBENCH101 index={target}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    source = args.tfrecord or target.with_name('nasbench_only108.tfrecord')
    if not source.is_file() and args.tfrecord is None:
        partial = source.with_suffix('.tfrecord.download')
        print(f'Downloading {URL}', flush=True)
        urlretrieve(URL, partial)
        if checksum(partial) != SHA256:
            raise ValueError('NAS-Bench-101 download SHA-256 mismatch')
        partial.replace(source)
    if checksum(source) != SHA256:
        raise ValueError('NAS-Bench-101 file does not match the official 108-epoch SHA-256')
    print(f'Building NAS-Bench-101 index at {target}', flush=True)
    count = build_index(source, target, SHA256)
    print(f'NASBENCH101 index={target} architectures={count}')


if __name__ == '__main__':
    main()
