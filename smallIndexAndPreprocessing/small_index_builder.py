import math
import re
import json
import nltk
from nltk.stem.porter import *
from nltk.corpus import stopwords

from inverted_index_gcp import InvertedIndex

nltk.download('stopwords')
english_stopwords = frozenset(stopwords.words('english'))
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)


def tokinize(text):
    tokens = []
    for token in RE_WORD.finditer(text.lower()):
        token = token.group()
        if token not in english_stopwords:
            tokens.append(token)
    return tokens


def read_jsonl(path):
    tmp = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:  # skip empty lines
                tmp.append(json.loads(line))
    data = []
    for curr in tmp:
        to_append = []
        for key in curr.keys():
            to_append.append(curr[key])
        data.append(tuple(to_append))
    return data


class small_index(InvertedIndex):
    def __init__(self):
        super().__init__()
        self.documents_len = {}
        self.N = 0
        all_documents = read_jsonl("smallIndexAndPreprocessing\\subset_articles_dedup.jsonl")
        tokinized_doc_bodies = [(id, tokinize(body)) for (id, title, body, anchor_text) in all_documents]
        for doc in tokinized_doc_bodies:
            self.add_doc(doc[0], doc[1])
            self.documents_len[doc[0]] = len(doc[1])
            self.N += 1
    def get_posting_list(self,word):
        return self._posting_list[word]


def calc_tf_idf(f, df, doc_len, N):
    TF = f / doc_len
    IDF = math.log(N / (1 + df))
    return TF * IDF