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

# read indexes and dictionaries from the GCP bucket , all index and dictionary's files are generated
# using the notebooks in "index_generating_notebooks"
body_index = InvertedIndex.read_index("postings_gcp", "index", "mohammad_bucket1")
body_index_path = "postings_gcp"
doc_len = read_file("body_related_globals", "doc_len_dict", "mohammad_bucket1")
doc_norm = doc_len
id_title = read_file("body_related_globals", "id_title_dict", "mohammad_bucket1")
BUCKET_NAME = "mohammad_bucket1"

title_index = InvertedIndex.read_index('title_postings', 'title_index', "mohammad_bucket1")
title_postings_dir = "title_postings"

anchor_text_index = InvertedIndex.read_index('anchor_text_postings', 'anchor_text_index', "mohammad_bucket1")
anchor_text_postings_dir = "anchor_text_postings"

# page rank and page view also generated using the notebooks
pagerank_dict = read_file("pr", "pagerank_dict", "mohammad_bucket1")
pageview_dict = read_file("pageview_dir", "pageview_dict", "mohammad_bucket1")

# find the average document length
avg_dl = sum([dl for doc_id,dl in doc_len.items()]) / len(doc_len)

# normalize the pageranks for use in compound ranking
normalized_pagerank = {}
max_pr = -1
for key in pagerank_dict.keys():
    max_pr = max(max_pr, math.log1p(pagerank_dict[key]))
for key in pagerank_dict.keys():
    normalized_pagerank[key] = math.log1p(1 + pagerank_dict[key]) / max_pr

# normalize the pageviews for use in compound ranking
normalized_pageview = {}
max_pageview = -1
for key in pageview_dict.keys():
    max_pageview = max(max_pageview, math.log1p(pageview_dict[key]))
for key in pagerank_dict.keys():
    normalized_pageview[key] = math.log1p(1 + pageview_dict[key]) / max_pageview

class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)


app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

# the following functions are the default searches implemented for body,title and anchor based searches .
# this functions are abstraction of the original search functions used in the flask application .
# each of them returns all the relevant results for the query .
def title_full_search_boolean(query) :
    title_index = globals().get("title_index")
    title_postings_dir = globals().get("title_postings_dir")
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")

    tokens = tokenize_fn(query)

    # used to count how many distict words each document hits
    doc_term_counter = {}
    for term in tokens:
        # read posting list corresponding to the given term
        posting_list = title_index.read_a_posting_list(title_postings_dir, term, bucket_name)
        for doc_id, tf in posting_list:
            doc_term_counter[doc_id] = doc_term_counter.get(doc_id, 0) + 1
    tuples_arr = list(doc_term_counter.items())
    return tuples_arr
def anchor_full_search_boolean(query) :
    anchor_text_index = globals().get("anchor_text_index")
    anchor_text_postings_dir = globals().get("anchor_text_postings_dir")
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")

    tokens = tokenize_fn(query)

    # used to count how many distict words each document hits
    doc_term_counter = {}
    for term in tokens:
        # read posing list for given term
        posting_list = anchor_text_index.read_a_posting_list(anchor_text_postings_dir, term, bucket_name)
        for doc_id, tf in posting_list:
            doc_term_counter[doc_id] = doc_term_counter.get(doc_id,0) + 1
    tuples_arr = list(doc_term_counter.items())

    return tuples_arr
def body_full_search_TF_IDF(query) :
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")
    body_index = globals().get("body_index") or globals().get("BODY_INDEX")
    body_index_path = globals().get("body_index_path") or globals().get("BODY_INDEX_PATH")
    doc_len = globals().get("doc_len") or globals().get("DOC_LEN")
    # doc_norm = globals().get("doc_norm") or globals().get("DOC_NORM")
    id_title = globals().get("id_title") or globals().get("ID_TITLE")
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")

    tokens = tokenize_fn(query)
    if not tokens:
        return []

    # term frequency for the query
    q_tf = Counter(tokens)
    # cosine similarity scores
    scores = defaultdict(float)
    # for each document , the size of the corresponding TF-IDF vector
    doc_vec_size = defaultdict(float)
    # number of documents in the corpus
    n_docs = len(doc_len)
    # size of the query TF-IDF vecotor
    query_vec_size = 0
    for term, tf_q in q_tf.items():
        if term not in body_index.df:
            continue
        # document frequency
        df = body_index.df[term]
        if df == 0:
            continue
        # simple idf calculation with smoothing
        idf = math.log10((n_docs + 1) / (df + 1)) + 1
        q_len = len(tokens)
        # current word's TF-IDF score
        query_tf_idf = (tf_q / q_len) * idf
        query_vec_size += query_tf_idf * query_tf_idf
        # read the posting list for the given term
        posting_list = body_index.read_a_posting_list(body_index_path, term, bucket_name)
        for doc_id, tf in posting_list:
            # find the TF-IDF score for the current term,doc
            doc_tf_idf = (1 + math.log10(tf)) * idf
            # update the document vector size and score
            doc_vec_size[doc_id] = doc_vec_size.get(doc_id, 0) + doc_tf_idf * doc_tf_idf
            scores[doc_id] = scores.get(doc_id, 0) + query_tf_idf * doc_tf_idf

    # divide by the size of the query and document TF-IDF vectors to achieve complete cosine similarly
    for doc_id in scores.keys():
        scores[doc_id] = scores[doc_id] / (math.sqrt(doc_vec_size[doc_id]) * math.sqrt(query_vec_size))

    scored = []
    for doc_id, score in scores.items():
        scored.append((doc_id, score))

    return scored

def BM25(query , k1 , k3 , b , used_index , index_path , doc_len_used , avg_doc_len) :
    bucket_name = globals().get("BODY_INDEX_BUCKET") or globals().get("BUCKET_NAME")
    tokenize_fn = globals().get("tokenize") or globals().get("TOKENIZE_FN")

    tokens = tokenize_fn(query)
    if not tokens:
        return []

    q_tf = Counter(tokens)
    scores = defaultdict(float)
    n_docs = len(doc_len)
    for term, tf_q in q_tf.items():
        if term not in used_index.df:
            continue
        df = used_index.df[term]
        if df == 0:
            continue
        # advanced IDF calculation suited for BM25
        idf = math.log10(1 + (n_docs - df + 0.5) / (df + 0.5))

        posting_list = used_index.read_a_posting_list(index_path, term, bucket_name)
        for doc_id, tf in posting_list:
            dl = doc_len_used
            if type(dl) is not int :
                dl = doc_len_used.get(doc_id, 0)
            # calculate BM25 for the current term,document
            doc_tf_idf = idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avg_doc_len))) * ((k3 + 1) * tf / (k3 + tf))
            # update the total for the current document
            scores[doc_id] = scores.get(doc_id, 0) + 1 * doc_tf_idf

    scored = []
    for doc_id, score in scores.items():
        scored.append((doc_id, score))

    return scored
def body_full_search_BM25(query) :
    body_index = globals().get("body_index") or globals().get("BODY_INDEX")
    body_index_path = globals().get("body_index_path") or globals().get("BODY_INDEX_PATH")
    doc_len = globals().get("doc_len") or globals().get("DOC_LEN")
    avg_dl = globals().get("avg_dl")

    # our hyper-parameters are set here
    k1 = 1.5
    k3 = 100
    b = 0.75

    return BM25(query, k1 , k3 , b , body_index , body_index_path, doc_len , avg_dl)
def title_full_search_BM25(query) :
    title_index = globals().get("title_index")
    title_postings_dir = globals().get("title_postings_dir")

    # our hyper-parameters are set here
    k1 = 1.2
    k3 = 100
    b = 0.3

    return BM25(query , k1 , k3 , b , title_index , title_postings_dir , 5 , 5)
def anchor_full_search_BM25(query) :
    anchor_text_index = globals().get("anchor_text_index")
    anchor_text_postings_dir = globals().get("anchor_text_postings_dir")

    k1 = 1.2
    k3 = 100
    b = 0.2

    return BM25(query , k1 , k3 , b , anchor_text_index , anchor_text_postings_dir , 5 , 5)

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

    body_res = body_full_search_BM25(query)
    title_res = title_full_search_boolean(query)
    anchor_res = anchor_full_search_boolean(query)

    max_body_score = max([score for doc_id,score in body_res])
    max_title_score = max([score for doc_id,score in title_res])
    max_anchor_score = max([score for doc_id,score in title_res])

    total_results = [doc_id for doc_id,score in body_res]
    total_results.extend([doc_id for doc_id,score in title_res])
    total_results.extend([doc_id for doc_id,score in anchor_res])
    total_results = list(set(total_results))

    scored_body = dict(body_res)
    scored_titles = dict(title_res)
    scored_anchor = dict(anchor_res)

    total_scored = []
    for doc_id in total_results:
        body_score_norm = scored_body.get(doc_id, 0) / max_body_score
        title_score_norm = scored_titles.get(doc_id,0) / max_title_score
        anchor_score_norm = scored_anchor.get(doc_id, 0) / max_anchor_score

        score = 0.55 * body_score_norm + 0.3 * title_score_norm + 0.15 * anchor_score_norm + 0.05 * normalized_pagerank[doc_id] + 0.05 * normalized_pageview[doc_id]
        # agreement bonus
        a = 0.1
        b = 0.05
        score += a * title_score_norm * body_score_norm
        score += b * anchor_score_norm * body_score_norm

        total_scored.append((doc_id , score))

    total_scored = sorted(total_scored, key=lambda x: x[1], reverse=True)[:100]

    res = [(doc_id , id_title[doc_id]) for doc_id,score in total_scored]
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
    id_title = globals().get("id_title") or globals().get("ID_TITLE")

    scored = body_full_search_TF_IDF(query)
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
    id_title = globals().get("id_title") or globals().get("ID_TITLE")

    tuples_arr = title_full_search_boolean(query)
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
    id_title = globals().get("id_title") or globals().get("ID_TITLE")

    tuples_arr = anchor_full_search_boolean(query)
    tuples_arr = sorted(tuples_arr, key=lambda x: x[1], reverse=True)
    res = [(doc_id,id_title.get(doc_id,"")) for doc_id,count in tuples_arr]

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

