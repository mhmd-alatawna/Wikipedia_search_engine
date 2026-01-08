import pickle
from pathlib import Path
from google.cloud import storage

from inverted_index_gcp import InvertedIndex


def mem(prefix=""):
    import os
    import psutil

    p = psutil.Process(os.getpid())
    mem_mb = p.memory_info().rss / (1024 ** 2)
    print(f"{prefix}Memory usage: {mem_mb:.2f} MB", flush=True)


mem()
PROJECT_ID = 'ir-final-project-480201'
def get_bucket(bucket_name):
    return storage.Client(PROJECT_ID).bucket(bucket_name)

def _open(path, mode, bucket=None):
    if bucket is None:
        return open(path, mode)
    return bucket.blob(path).open(mode)

def read_file(base_dir , name , bucket_name) :
    path = f'{Path(base_dir)}/{name}.pkl'
    bucket = None if bucket_name is None else get_bucket(bucket_name)
    with _open(path, 'rb', bucket) as f:
        return pickle.load(f)