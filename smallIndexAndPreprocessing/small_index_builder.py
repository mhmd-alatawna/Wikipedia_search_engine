import re
import json
import nltk
from nltk.stem.porter import *
from nltk.corpus import stopwords

from inverted_index_gcp import InvertedIndex



nltk.download('stopwords')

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

class tokinizer :
    def __init__(self):
        pass

    def tokinize(self , text):
        pass

    english_stopwords = frozenset(stopwords.words('english'))
    corpus_stopwords = ["category", "references", "also", "external", "links",
                        "may", "first", "see", "history", "people", "one", "two",
                        "part", "thumb", "including", "second", "following",
                        "many", "however", "would", "became"]

    all_stopwords = english_stopwords.union(corpus_stopwords)
    RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)


class small_index:
    def __init__(self):
        self.index = InvertedIndex()
        all_documents = read_jsonl("subset_articles_dedup.jsonl")
        only_doc_body = [(id, body) for (id, title, body, anchor_text) in all_documents]