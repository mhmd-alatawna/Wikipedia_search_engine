import pickle
import re
from pathlib import Path

from google.cloud import storage

from inverted_index_gcp import InvertedIndex


# def load_stopwords(path: str) :
#     with open(path, "r", encoding="utf-8") as f:
#         return frozenset(line.strip() for line in f if line.strip())
#
# english_stopwords = load_stopwords("stop_words.txt")
# RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)
#
# def tokenize(text):
#     tokens = []
#     for token in RE_WORD.finditer(text.lower()):
#         token = token.group()
#         if token not in english_stopwords:
#             tokens.append(token)
#     return tokens

# tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
# print(tokenize_fn("hello world hi didn't want"))

# from google.cloud import storage
# PROJECT_ID = 'ir-final-project-480201'
# client = storage.Client(PROJECT_ID)
# bucket = client.bucket("mohammad_bucket1")
#
# for b in client.list_blobs(bucket, prefix="postings_gcp/"):
#     print(b.name)

# body_index = InvertedIndex.read_index("postings_gcp" , "index" , "mohammad_bucket1")
# print(len(body_index.df))
# print(len(body_index.posting_locs))
# print(body_index.df["name"])
# print(body_index.posting_locs["name"])



# to read the posting locs of a given word we do :


# def _hash(s):
#     return hashlib.blake2b(bytes(s, encoding='utf8'), digest_size=5).hexdigest()

# NUM_BUCKETS = 124
# def token2bucket_id(token):
#   return int(_hash(token),16) % NUM_BUCKETS

# def get_posting_locs(index , w) :
#     bucket_name = "mohammad_bucket1"
#     file_name = f'{token2bucket_id(w)}_posting_gcp.bin'
#     index.read_index("posting_gcp" , file_name , bucket_name)


import pickle
import re
from pathlib import Path

from collections import Counter, defaultdict
import math

from google.cloud import storage

from inverted_index_gcp import InvertedIndex

PROJECT_ID = 'ir-final-project-480201'
def get_bucket(bucket_name):
    return storage.Client(PROJECT_ID).bucket(bucket_name)

def _open(path, mode, bucket=None):
    if bucket is None:
        return open(str(path), mode)
    return bucket.blob(str(path)).open(mode)

def read_file(base_dir , name , bucket_name) :
    path = f'{Path(base_dir)}/{name}.pkl'
    bucket = None if bucket_name is None else get_bucket(bucket_name)
    with _open(path, 'rb', bucket) as f:
        return pickle.load(f)




def load_stopwords(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return frozenset(line.strip() for line in f if line.strip())


english_stopwords = load_stopwords("stop_words.txt")
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    tokens = []
    for token in RE_WORD.finditer(text.lower()):
        token = token.group()
        if token not in english_stopwords:
            tokens.append(token)
    return tokens

body_index = InvertedIndex.read_index("postings_gcp" , "index" , "mohammad_bucket1")
body_index_path = "postings_gcp"
doc_len = read_file("body_related_globals","doc_len_dict","mohammad_bucket1")
doc_norm = {}
id_title = read_file("body_related_globals","id_title_dict","mohammad_bucket1")
BUCKET_NAME = "mohammad_bucket1"

def search_body(query):
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the
        staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    # BEGIN SOLUTION
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
    body_index = globals().get("body_index") or globals().get("BODY_INDEX")
    body_index_path = globals().get("body_index_path") or globals().get("BODY_INDEX_PATH")
    doc_len = globals().get("doc_len") or globals().get("DOC_LEN")
    # doc_norm = globals().get("doc_norm") or globals().get("DOC_NORM")
    id_title = globals().get("id_title") or globals().get("ID_TITLE")
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")

    missing = [
        name for name, value in [
            ("tokenize", tokenize_fn),
            ("body_index", body_index),
            ("body_index_path", body_index_path),
            ("doc_len", doc_len),
            # ("doc_norm", doc_norm),
            ("id_title", id_title),
        ] if value is None
    ]
    if missing:
        raise RuntimeError(f"search_body missing setup: {', '.join(missing)}")

    tokens = tokenize_fn(query)

    q_tf = Counter(tokens)
    scores = defaultdict(float)
    query_norm_sq = 0.0
    n_docs = len(doc_len)

    for term, tf_q in q_tf.items():
        if term not in body_index.df:
            continue
        df = body_index.df[term]
        if df == 0:
            continue
        idf = math.log10(n_docs / df)
        w_q = tf_q * idf
        query_norm_sq += w_q * w_q

        posting_list = body_index.read_a_posting_list(body_index_path, term, bucket_name)
        for doc_id, tf in posting_list:
            dl = doc_len.get(doc_id)
            if not dl:
                continue
            w_d = (tf / dl) * idf
            scores[doc_id] += w_q * w_d

    query_norm = math.sqrt(query_norm_sq)

    scored = []
    for doc_id, score in scores.items():
        scored.append((doc_id, score))
        # denom = doc_norm.get(doc_id, 0.0) * query_norm
        # if denom > 0:
        #     scored.append((doc_id, score / denom))

    scored.sort(key=lambda x: x[1], reverse=True)
    res = [(doc_id, id_title[doc_id]) for doc_id, _ in scored[:100] if doc_id in id_title]
    # END SOLUTION
    return res


print(search_body("name"))