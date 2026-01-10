import pickle
import re
from pathlib import Path

from flask import Flask, request, jsonify
from collections import Counter, defaultdict
import math

from google.cloud import storage

from inverted_index_gcp import InvertedIndex

PROJECT_ID = 'ir-final-project-480201'


def get_bucket(bucket_name):
    return storage.Client(PROJECT_ID).bucket(bucket_name)


def _open(path, mode, bucket=None):
    if bucket is None:
        return open(path, mode)
    return bucket.blob(path).open(mode)


def read_file(base_dir, name, bucket_name):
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


body_index = InvertedIndex.read_index("postings_gcp", "index", "mohammad_bucket1")
body_index_path = "postings_gcp"
doc_len = read_file("body_related_globals", "doc_len_dict", "mohammad_bucket1")
doc_norm = {}
id_title = read_file("body_related_globals", "id_title_dict", "mohammad_bucket1")
BUCKET_NAME = "mohammad_bucket1"

title_index = InvertedIndex.read_index('title_postings', 'title_index', "mohammad_bucket1")
title_postings_dir = "title_postings"

anchor_text_index = InvertedIndex.read_index('anchor_text_postings', 'anchor_text_index', "mohammad_bucket1")
anchor_text_postings_dir = "anchor_text_postings"


pagerank_dict = read_file("pr", "pagerank_dict", "mohammad_bucket1")
pageview_dict = read_file("pageview_dir", "pageview_dict", "mohammad_bucket1")


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)


app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False


@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''

    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION

    # index = small_index()
    # relevant_docs = {}
    # for word in tokinize(query.lower()):
    #     if index.df.get(word, None) is None:
    #         continue
    #     posting_lst = index.get_posting_list(word)
    #     df = index.df[word]
    #     for doc_id, f in posting_lst:
    #         if relevant_docs.get(doc_id) is None:
    #             relevant_docs[doc_id] = 0
    #         relevant_docs[doc_id] += calc_tf_idf(f, df, index.documents_len[doc_id], index.N)
    # relevant_docs = relevant_docs.items()
    # relevant_docs = sorted(relevant_docs, key=lambda x: x[1])
    # return relevant_docs[:100]

    # END SOLUTION
    return jsonify(res)


@app.route("/search_body")
def search_body():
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
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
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
    if not tokens:
        return jsonify(res)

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
            dl = doc_len.get(doc_id, 0)
            if not dl:
                continue
            w_d = (tf / dl) * idf
            scores[doc_id] += w_q * w_d

    if query_norm_sq == 0.0:
        return jsonify(res)
    query_norm = math.sqrt(query_norm_sq)

    scored = []
    for doc_id, score in scores.items():
        scored.append((doc_id, score))
        # denom = doc_norm.get(doc_id, 0.0) * query_norm
        # if denom > 0:
        #     scored.append((doc_id, score / denom))

    scored.sort(key=lambda x: x[1], reverse=True)
    res = [(doc_id, id_title.get(doc_id, "")) for doc_id, _ in scored[:100] if doc_id in id_title]
    # END SOLUTION
    return jsonify(res)


@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    title_index = globals().get("title_index")
    title_postings_dir = globals().get("title_postings_dir")
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
    id_title = globals().get("id_title") or globals().get("ID_TITLE")
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")

    missing = [
        name for name, value in [
            ("title_index", title_index),
            ("tokenize", tokenize_fn),
            ("id_title", id_title),
        ] if value is None
    ]
    if missing:
        raise RuntimeError(f"search_body missing setup: {', '.join(missing)}")

    tokens = tokenize_fn(query)
    if not tokens:
        return jsonify(res)

    doc_term_counter = {}
    for term in tokens:
        posting_list = title_index.read_a_posting_list(title_postings_dir, term, bucket_name)
        for doc_id, tf in posting_list:
            doc_term_counter[doc_id] = doc_term_counter.get(doc_id,0) + 1
    tuples_arr = list(doc_term_counter.items())
    tuples_arr = sorted(tuples_arr, key=lambda x: x[1], reverse=True)
    res = [(doc_id,id_title[doc_id]) for doc_id,count in tuples_arr]

    # END SOLUTION
    return jsonify(res)


@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    # BEGIN SOLUTION
    anchor_text_index = globals().get("anchor_text_index")
    anchor_text_postings_dir = globals().get("anchor_text_postings_dir")
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
    id_title = globals().get("id_title") or globals().get("ID_TITLE")
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")

    missing = [
        name for name, value in [
            ("anchor_text_index", anchor_text_index),
            ("tokenize", tokenize_fn),
            ("id_title", id_title),
        ] if value is None
    ]
    if missing:
        raise RuntimeError(f"search_body missing setup: {', '.join(missing)}")

    tokens = tokenize_fn(query)
    if not tokens:
        return jsonify(res)

    doc_term_counter = {}
    for term in tokens:
        posting_list = anchor_text_index.read_a_posting_list(anchor_text_postings_dir, term, bucket_name)
        for doc_id, tf in posting_list:
            doc_term_counter[doc_id] = doc_term_counter.get(doc_id,0) + 1
    tuples_arr = list(doc_term_counter.items())
    tuples_arr = sorted(tuples_arr, key=lambda x: x[1], reverse=True)
    res = [(doc_id,id_title[doc_id]) for doc_id,count in tuples_arr]

    # END SOLUTION
    return jsonify(res)


@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs.
        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
        return jsonify(res)
    # BEGIN SOLUTION

    pagerank_dict = globals().get("pagerank_dict")

    missing = [
        name for name, value in [
            ("pagerank_dict", pagerank_dict),
        ] if value is None
    ]
    if missing:
        raise RuntimeError(f"search_body missing setup: {', '.join(missing)}")

    for id in wiki_ids:
        res.append(pagerank_dict[id])

    # END SOLUTION
    return jsonify(res)


@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
        return jsonify(res)
    # BEGIN SOLUTION

    pageview_dict = globals().get("pageview_dict")

    missing = [
        name for name, value in [
            ("pageview_dict", pageview_dict),
        ] if value is None
    ]
    if missing:
        raise RuntimeError(f"search_body missing setup: {', '.join(missing)}")

    for id in wiki_ids:
        res.append(pageview_dict[id])

    # END SOLUTION
    return jsonify(res)


def run(**options):
    app.run(**options)


if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
