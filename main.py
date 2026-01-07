import re

from inverted_index_gcp import InvertedIndex


def load_stopwords(path: str) :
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

# tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
# print(tokenize_fn("hello world hi didn't want"))

# from google.cloud import storage
# PROJECT_ID = 'ir-final-project-480201'
# client = storage.Client(PROJECT_ID)
# bucket = client.bucket("mohammad_bucket1")
#
# for b in client.list_blobs(bucket, prefix="postings_gcp/"):
#     print(b.name)

body_index = InvertedIndex.read_index("postings_gcp" , "index" , "mohammad_bucket1")
print(len(body_index.df))
print(len(body_index.term_total))
print(len(body_index.posting_locs))
print(body_index.df["name"])
print(body_index.term_total["name"])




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
