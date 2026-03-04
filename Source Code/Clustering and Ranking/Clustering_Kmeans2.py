#!/usr/bin/env python
# coding: utf-8

# In[65]:


import pandas as pd
import nltk
import numpy as np
import re
from nltk.corpus import stopwords
nltk.download('stopwords')
from nltk.stem.snowball import SnowballStemmer
stemmer = SnowballStemmer("english")
from sklearn.feature_extraction.text import TfidfVectorizer
nltk.download('punkt')
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt 


# In[66]:


df = pd.read_csv('Natural_Disaster.csv')
df2 = pd.read_csv('ManMade_Disaster.csv')
df3 = pd.read_csv('Accidents_Disaster.csv')


# In[67]:


frames = [df,df2,df3] 
result = pd.concat(frames) 
print(result) 


# In[68]:


result = result.drop('Unnamed: 0', axis=1)
result=result.reset_index(drop=True)
df=result


# In[69]:


print(df)


# In[70]:


tweets = []
tweet_id = []
for i in range(df.shape[0]):
    if (df.loc[i]['tweets'] == df.loc[i]['tweets']):
        tweets.append(df.loc[i]['tweets'])
        tweet_id.append(df.loc[i]['tweet_id'])


# In[71]:


m = {}
for i,j in enumerate(tweet_id):
     m[tweets[i]]=j


# In[72]:


# print(tweets)
print(len(tweets))
print((df.loc[1]['tweets']))
print(tweets[1])


# In[73]:


def tokenize_and_stem(text):
    tokens = [word for sent in nltk.sent_tokenize(text) for word in nltk.word_tokenize(sent)]
    filtered_tokens = []
    
    for token in tokens:
        if re.search('[a-zA-Z]', token):
            filtered_tokens.append(token)
#     stems = [stemmer.stem(t) for t in filtered_tokens]
#     return stems
    return filtered_tokens


# In[74]:


tfidf_vectorizer = TfidfVectorizer(max_df=0.5 , min_df=1 ,max_features=200000,
                                  stop_words='english',
                                 use_idf=True, tokenizer=tokenize_and_stem, 
                                 ngram_range=(1,2))

get_ipython().run_line_magic('time', 'tfidf_matrix = tfidf_vectorizer.fit_transform(tweets)')

#Shape of returned Tf-idf-weighted document-term matrix.
#Shape: sparse matrix, [n_samples, n_features]
print(tfidf_matrix.shape) 


# In[20]:


print(tfidf_vectorizer.vocabulary_)


# In[29]:


#Taking 15000 tweets to avoid memory error


# In[76]:


from sklearn.metrics.pairwise import cosine_similarity

#Compute cosine similarity between samples in X and Y.
#cosine_similarity() returns an array with shape (n_samples_X, n_samples_Y).
#Here we will get distance of 94 tweets to all 94 tweets.
dist = 1 - cosine_similarity(tfidf_matrix)
print(dist.shape)


# In[27]:


#So, ideally the distance of a tweet-vector to itself should be zero.
print (dist[0][0])
print (dist[2][2])
print (dist[3][3])


# In[28]:


# for i in range(0,6054):
#     if(dist[i][i]>0.01):
#         print(dist[i][i])
    


# In[13]:


# We run Kmeans 300 times for 25 clusters.
num_clusters = 10

km = KMeans(n_clusters=num_clusters)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km.fit(tfidf_matrix)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters = km.labels_.tolist()


# In[14]:


# We run Kmeans 300 times for 25 clusters.
num_clusters1 = 15

km1 = KMeans(n_clusters=num_clusters1)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km1.fit(tfidf_matrix)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters1 = km1.labels_.tolist()


# In[37]:


# We run Kmeans 300 times for 25 clusters.
num_clusters2 = 25

km2 = KMeans(n_clusters=num_clusters2)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km2.fit(tfidf_matrix)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters2 = km2.labels_.tolist()


# In[ ]:





# In[15]:


k=num_clusters


# In[16]:


dic={}
for i in (clusters):
    dic[i]=[]
for i in range(len(clusters)):
    dic[clusters[i]].append(tweets[i])


# In[17]:


dic1={}
for i in (clusters1):
    dic1[i]=[]
for i in range(len(clusters1)):
    dic1[clusters1[i]].append(tweets[i])


# In[38]:


dic2={}
for i in (clusters2):
    dic2[i]=[]
for i in range(len(clusters2)):
    dic2[clusters2[i]].append(tweets[i])


# In[18]:


#Finding out the most frequent words in the clusters. 

from collections import Counter,defaultdict
cluster_theme = []
for j in range(k):
    words = []
#     for i in range(6054):
#         if frame.loc[i]['cluster'] == j:
#             words += frame.loc[i]['tweets'].split()
    for i in dic[j]:
        words += i.split()
            
    word_counts = Counter(words) #counts the number each time a word appears
    cluster_theme.append(word_counts.most_common(10))


# In[19]:


#Finding out the most frequent words in the clusters. 

from collections import Counter,defaultdict
cluster_theme2 = []
for j in range(15):
    words2 = []
#     for i in range(6054):
#         if frame.loc[i]['cluster'] == j:
#             words += frame.loc[i]['tweets'].split()
    for i in dic1[j]:
        words2 += i.split()
            
    word_counts2 = Counter(words2) #counts the number each time a word appears
    cluster_theme2.append(word_counts2.most_common(10))


# In[ ]:


5 - 88
10 - 84
15 - 80


# In[58]:


#Finding out the most frequent words in the clusters. 

from collections import Counter,defaultdict
cluster_theme2 = []
for j in range(25):
    words2 = []
#     for i in range(6054):
#         if frame.loc[i]['cluster'] == j:
#             words += frame.loc[i]['tweets'].split()
    for i in dic2[j]:
        words2 += i.split()
            
    word_counts2 = Counter(words2) #counts the number each time a word appears
    cluster_theme2.append(word_counts2.most_common(15))


# In[52]:


cluster_theme


# In[21]:


lis1 = []
for i in range(0,k):
    word = ""
    for j in cluster_theme[i]:
        word = word + j[0] + " "
    lis1.append(word[:-1])


# In[22]:


lis1


# In[59]:


cluster_theme2


# In[60]:


lis2 = []
for i in range(0,25):
    word = ""
    for j in cluster_theme2[i]:
        word = word + j[0] + " "
    lis2.append(word[:-1])


# In[61]:


lis2


# In[26]:


for i in range(0,k):    
    res = {'tweets': dic[i], 'cluster': i }
    frame = pd.DataFrame(res, index = range(len(dic[i])) , columns = [ 'tweets', 'cluster'])
    frame.to_csv('K10/clustered_tweets_events'+str(i)+'.csv', index_label=False)


# In[27]:


for i in range(0,15):    
    res = {'tweets': dic1[i], 'cluster': i }
    frame = pd.DataFrame(res, index = range(len(dic1[i])) , columns = [ 'tweets', 'cluster'])
    frame.to_csv('K15/clustered_tweets_events'+str(i)+'.csv', index_label=False)


# In[48]:


for i in range(0,25):    
    res = {'tweets': dic2[i], 'cluster': i }
    frame = pd.DataFrame(res, index = range(len(dic2[i])) , columns = [ 'tweets', 'cluster'])
    frame.to_csv('K25/clustered_tweets_events'+str(i)+'.csv', index_label=False)


# In[62]:


df2 = pd.DataFrame(lis2)


# In[63]:


df2.to_csv('cluster_words.csv', index_label = False)


# In[66]:


tfidf_vectorizer = TfidfVectorizer(max_df=0.5 , min_df=1 ,max_features=200000,
                                  stop_words='english',
                                 use_idf=True, tokenizer=tokenize_and_stem, 
                                 ngram_range=(1,2))

get_ipython().run_line_magic('time', 'tfidf_matrix = tfidf_vectorizer.fit_transform(tweets[15000:])')

#Shape of returned Tf-idf-weighted document-term matrix.
#Shape: sparse matrix, [n_samples, n_features]
print(tfidf_matrix.shape) 


# In[68]:


from sklearn.metrics.pairwise import cosine_similarity

#Compute cosine similarity between samples in X and Y.
#cosine_similarity() returns an array with shape (n_samples_X, n_samples_Y).
#Here we will get distance of 94 tweets to all 94 tweets.
dist = 1 - cosine_similarity(tfidf_matrix)
print(dist.shape)


# In[ ]:





# In[64]:


#So, ideally the distance of a tweet-vector to itself should be zero.
print (dist[0][0])
print (dist[2][2])
print (dist[3][3])


# In[70]:


# We run Kmeans 300 times for 25 clusters.
num_clusters2 = 10

km2 = KMeans(n_clusters=num_clusters2)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km2.fit(tfidf_matrix)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters2 = km2.labels_.tolist()


# In[73]:





# In[74]:


dic2={}
for i in (clusters2):
    dic2[i]=[]
for i in range(len(clusters2)):
    dic2[clusters2[i]].append(tweets[15000+i])


# In[75]:


dic2


# In[81]:


for i in range(0,k):    
    res = {'tweets': dic2[i], 'cluster': i }
    frame = pd.DataFrame(res, index = range(len(dic2[i])) , columns = [ 'tweets', 'cluster'])
    frame.to_csv('K10_1/clustered_tweets_events'+str(i)+'.csv', index_label=False)


# In[76]:


#Finding out the most frequent words in the clusters. 

from collections import Counter,defaultdict
cluster_theme3 = []
for j in range(k):
    words3 = []
#     for i in range(6054):
#         if frame.loc[i]['cluster'] == j:
#             words += frame.loc[i]['tweets'].split()
    for i in dic2[j]:
        words3 += i.split()
            
    word_counts3 = Counter(words3) #counts the number each time a word appears
    cluster_theme3.append(word_counts3.most_common(5))


# In[77]:


cluster_theme3


# In[78]:


lis3 = []
for i in range(0,10):
    word = ""
    for j in cluster_theme3[i]:
        word = word + j[0] + " "
    lis3.append(word[:-1])


# In[79]:


lis3


# In[80]:


df3 = pd.DataFrame(lis3)
df3.to_csv('cluster_words1.csv', index_label = False)


# In[ ]:




