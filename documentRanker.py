import math

from smallIndexAndPreprocessing.small_index_builder import small_index, tokinize


def calc_tf_idf(f, df, doc_len, N):
    TF = f / doc_len
    IDF = math.log(N / (1 + df))
    return TF * IDF


def search(query):
    index = small_index()
    relevant_docs = {}
    for word in tokinize(query.lower()):
        if index.df.get(word, None) is None:
            continue
        posting_lst = index.get_posting_list(word)
        df = index.df[word]
        for doc_id, f in posting_lst:
            if relevant_docs.get(doc_id) is None:
                relevant_docs[doc_id] = 0
            relevant_docs[doc_id] += calc_tf_idf(f, df, index.documents_len[doc_id], index.N)
    relevant_docs = relevant_docs.items()
    relevant_docs = sorted(relevant_docs, key=lambda x: x[1],reverse=True)
    return relevant_docs[:100]


print(search("Mount Everest climbing expeditions"))