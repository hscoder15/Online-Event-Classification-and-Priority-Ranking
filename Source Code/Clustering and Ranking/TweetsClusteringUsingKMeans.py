#!/usr/bin/env python
# coding: utf-8

# In[2]:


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


# In[3]:


df = pd.read_csv('Natural_Disaster.csv')
df2 = pd.read_csv('ManMade_Disaster.csv')
df3 = pd.read_csv('Accidents_Disaster.csv')


# In[3]:


# df = pd.read_csv('20210306_004548_sahkprotests_tweets.csv')
# df2 = pd.read_csv('20210306_234224_farmersprotests_tweets_1.csv')
# df3 = pd.read_csv('20210311_191748_womensday_tweets.csv')
# df4 = pd.read_csv('20210311_211924_earthquakes_tweets.csv')
# df5 = pd.read_csv('20210311_233046_CAA_tweets.csv')
# df6 = pd.read_csv('20210312_022640_myanmar_tweets.csv')


# In[4]:


# frames = [df,df2,df3,df4,df5,df6] 
# result = pd.concat(frames) 
# print(result) 


# In[5]:


# print(result.shape[0])
# df=result


# In[6]:


# result=result.reset_index(drop=True)
# df=result


# In[7]:


# print(df['text'][16804])


# ## Create new column

# In[8]:


# df['urls'] = np.nan


# ## Extracting tweets and removing nan

# In[4]:


tweets = []
tweet_id = []
for i in range(df.shape[0]):
    if (df.loc[i]['tweets'] == df.loc[i]['tweets']):
        tweets.append(df.loc[i]['tweets'])
        tweet_id.append(df.loc[i]['tweet_id'])


# In[5]:


tweets2 = []
tweet_id2 = []
for i in range(df2.shape[0]):
    if (df2.loc[i]['tweets'] == df2.loc[i]['tweets']):
        tweets2.append(df2.loc[i]['tweets'])
        tweet_id2.append(df2.loc[i]['tweet_id'])


# In[6]:


tweets3 = []
tweet_id3 = []
for i in range(df3.shape[0]):
    if (df3.loc[i]['tweets'] == df3.loc[i]['tweets']):
        tweets3.append(df3.loc[i]['tweets'])
        tweet_id3.append(df3.loc[i]['tweet_id'])


# In[9]:


print(len(tweets), len(tweets2) , len(tweets3))


# In[49]:


m = {}
for i,j in enumerate(tweet_id):
     m[tweets[i]]=j


# In[50]:


m2 = {}
for i,j in enumerate(tweet_id2):
     m2[tweets2[i]]=j


# In[51]:


m3 = {}
for i,j in enumerate(tweet_id3):
     m3[tweets3[i]]=j


# In[52]:


m


# In[6]:


# print(tweets)
print(len(tweets))
print((df.loc[1]['tweets']))
print(tweets[1])


# In[7]:


# tweets = []
# for i in range(df.shape[0]):
#     if (df.loc[i]['text'] == df.loc[i]['text']):
#         tweets.append(df.loc[i]['text'])


# In[8]:


# print(len(tweets))
# print((result.loc[1]['text']))
# print(tweets[1])


# ## Skip Cleaning Process as Tweets are already cleaned

# ## Remove URL AND @

# In[11]:


for i,v in enumerate(tweets):     
    new_tweet = []
    #url
    remove_url = []
    remove_rate = []
#     print(i)
    remove_url = re.findall("http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+", (v))
    #@
#     remove_bracket = re.findall("[.*]", (v))
    remove_rate = re.findall('@\w+[:," ",")"]',(v))
#     print(remove_rate)
    for text in v.split():
        text2=text+" "
#         print(text,text not in remove_rate)
        if text not in remove_url and text2 not in remove_rate:
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
    tweets[i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in tweets:
    print (v[:50])


# In[12]:


tweets[16794]


# ## Remove STOPWORDS

# In[13]:


stopword_list = set(stopwords.words('english'))
print(stopword_list)
print(len(stopword_list))


# In[14]:


#Stopwords removal-Round-1
for i,tweet in enumerate(tweets):
    write_tweet = []
    words = re.findall(r'\w+',tweet)
#     print(words)
    for text in words:
        text = text.lower()
        if text not in stopword_list:
            write_tweet.append(text)
    write_tweet = ' '.join(write_tweet)
    tweets[i] = write_tweet

# print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for text in tweets:
    print (text[:50])


# In[15]:


#Adding new stopwords after analyzing the tweets above.
for text in ['rt','lolz',"i've",'the','to','a','of','in','on','is','and','i','-','it']:
    stopword_list.add(text) 


# In[16]:


##Stopwords removal-Round-2
for i,tweet in enumerate(tweets):
    write_tweet = []
    words = re.findall(r'\w+',tweet)
#     print(words)
    for text in words:
        text = text.lower()
        if text not in stopword_list:
            write_tweet.append(text)
    write_tweet = ' '.join(write_tweet)
    tweets[i] = write_tweet

print(len(tweets))
# print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for text in tweets[:30]:
    print (text[:50])


# In[17]:


tweets


# In[18]:


#Removing duplicate tweets i.e. Retweets removed.
tweets_1=tweets
tweet_duplicates = list(set(tweets_1))


# In[19]:


print(len(tweet_duplicates))


# In[20]:


print(tweet_duplicates[:50])


# ## Saving cleaned tweets in a file on the disk

# In[21]:


df_text = pd.DataFrame(data=tweet_duplicates,columns=['text'])
df_text.to_csv('TweetsClustering_cleaned_tweets.csv',index_label=False)
data = pd.read_csv('TweetsClustering_cleaned_tweets.csv') 
data.head()


# In[95]:


tweets=tweet_duplicates


# In[24]:


for i,tweet in enumerate(tweets):
    write_tweet = []
    for text in tweet.split():
        words = re.findall(r'\w+',text)
        for word in words:
            write_tweet.append(stemmer.stem(word))
    tweets[i] = ' '.join(write_tweet)
    
print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for each in tweets:
    print (each[:50])
    


# In[52]:


df_text = pd.DataFrame(data=tweets,columns=['text'])
df_text.to_csv('TweetsClustering_cleaned_tweets_Final.csv',index_label=False)
data = pd.read_csv('TweetsClustering_cleaned_tweets_Final.csv') 
data.head()


# ## TfIdf

# In[12]:


def tokenize_and_stem(text):
    tokens = [word for sent in nltk.sent_tokenize(text) for word in nltk.word_tokenize(sent)]
    filtered_tokens = []
    
    for token in tokens:
        if re.search('[a-zA-Z]', token):
            filtered_tokens.append(token)
            
    return filtered_tokens


# In[32]:


get_ipython().run_line_magic('pinfo', 'TfidfVectorizer')


# In[10]:


tweets


# In[13]:


tfidf_vectorizer = TfidfVectorizer(max_df=0.5 , min_df=1 ,max_features=200000,
                                  stop_words='english',
                                 use_idf=True, tokenizer=tokenize_and_stem, 
                                 ngram_range=(1,2))

get_ipython().run_line_magic('time', 'tfidf_matrix = tfidf_vectorizer.fit_transform(tweets)')

#Shape of returned Tf-idf-weighted document-term matrix.
#Shape: sparse matrix, [n_samples, n_features]
print(tfidf_matrix.shape) 


# In[14]:


get_ipython().run_line_magic('time', 'tfidf_matrix2 = tfidf_vectorizer.fit_transform(tweets2)')

#Shape of returned Tf-idf-weighted document-term matrix.
#Shape: sparse matrix, [n_samples, n_features]
print(tfidf_matrix2.shape) 


# In[15]:


get_ipython().run_line_magic('time', 'tfidf_matrix3 = tfidf_vectorizer.fit_transform(tweets3)')

#Shape of returned Tf-idf-weighted document-term matrix.
#Shape: sparse matrix, [n_samples, n_features]
print(tfidf_matrix3.shape) 


# In[12]:


(tfidf_matrix)


# In[13]:


#The learned idf vector (global term weights).
tfidf_vectorizer.idf_


# In[14]:


'''A index vocabulary (dictionary) of the words of the tweets.
Using these features, we can convert tweets into a vector space,
where each dictionary value of the feature is the correspondig index, 
so the first term of the vector represents the “bomb” term of our vocabulary, 
the second represents “bomb suspect” and so on. 
But, we’re going to use the Tf-idf-weighted values to represent each term in our vector space.'''
tfidf_vectorizer.vocabulary_


# In[15]:


terms = tfidf_vectorizer.get_feature_names()
terms


# In[20]:


'''Cosine similarity gives a useful measure of how similar two tweets 
are likely to be in terms of their subject matter.'''
from sklearn.metrics.pairwise import cosine_similarity

#Compute cosine similarity between samples in X and Y.
#cosine_similarity() returns an array with shape (n_samples_X, n_samples_Y).
#Here we will get distance of 94 tweets to all 94 tweets.
dist = 1 - cosine_similarity(tfidf_matrix)
dist.shape


# In[21]:


#So, ideally the distance of a tweet-vector to itself should be zero.
print (dist[0][0])
print (dist[2][2])
print (dist[3][3])


# In[23]:


# for i in range(0,5720):
#     if(dist[i][i]>0.01):
#         print(dist[i][i])
    


# In[24]:


# We run Kmeans 300 times for 25 clusters.
num_clusters = 5

km = KMeans(n_clusters=num_clusters)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km.fit(tfidf_matrix)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters = km.labels_.tolist()


# In[25]:


# We run Kmeans 300 times for 25 clusters.
num_clusters2 = 5

km2 = KMeans(n_clusters=num_clusters2)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km2.fit(tfidf_matrix2)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters2 = km2.labels_.tolist()


# In[26]:


# We run Kmeans 300 times for 25 clusters.
num_clusters3 = 3

km3 = KMeans(n_clusters=num_clusters3)

#km.fit() runs the KMeans clustering algorithm by default, 300 times.
get_ipython().run_line_magic('time', 'km3.fit(tfidf_matrix3)')

#Cluster Labels of each point i.e. each corresponding tweet. 
clusters3 = km3.labels_.tolist()


# In[27]:


print( len(clusters))
"Printing clusters of first 10 tweets:",clusters[:10]


# In[31]:


k=num_clusters
k2 = num_clusters2
k3 = num_clusters3


# In[22]:


# Return matrix of dimensions [n_clusters, n_features]
print (km.cluster_centers_.shape)
km.cluster_centers_


# ## Saving Each tweet cluster wise

# In[28]:


dic={}
for i in (clusters):
    dic[i]=[]
for i in range(len(clusters)):
    dic[clusters[i]].append(tweets[i])


# In[29]:


dic2={}
for i in (clusters2):
    dic2[i]=[]
for i in range(len(clusters2)):
    dic2[clusters2[i]].append(tweets2[i])


# In[30]:


dic3={}
for i in (clusters3):
    dic3[i]=[]
for i in range(len(clusters3)):
    dic3[clusters3[i]].append(tweets3[i])


# In[24]:


print(dic)


# In[32]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[33]:


each_cluster2=[]
cluster_no2=[]
for i in range(0,k2):
    cluster_no2.append(i)
    each_cluster2.append(len(dic2[i]))


# In[34]:


each_cluster3=[]
cluster_no3=[]
for i in range(0,k3):
    cluster_no3.append(i)
    each_cluster3.append(len(dic3[i]))


# In[35]:


each_cluster


# In[36]:


each_cluster2


# In[37]:


each_cluster3


# In[38]:


import tweepy

#Add your credentials here
twitter_keys = {
        'consumer_key':        'pnGaLu3dajVFI5lGEJ931VRp9',
        'consumer_secret':     'dpdS7iGUyieJ1Y76zhpnHsYi19zhgao6B9miNtaZFHDc70nzTF',
        'access_token_key':    '1367161401140158468-DAcebNRRGVR2htFmP0hxLxl6S7N4hw',
        'access_token_secret': 'ZHgF3Dz53gIXjE4C5qP6Gi3t9PcY4aH67gtuIKfsehAFi'
    }

#Setup access to API
auth = tweepy.OAuthHandler(twitter_keys['consumer_key'], twitter_keys['consumer_secret'])
auth.set_access_token(twitter_keys['access_token_key'], twitter_keys['access_token_secret'])

api = tweepy.API(auth)

#Make call on home timeline, print each tweets text
# public_tweets = api.home_timeline()
# print(len(public_tweets))
# for tweet in public_tweets:
#     print(tweet.text)

api.get_status
idx = 222082147291369472
tweet = api.get_status(idx)
print(tweet)


# In[26]:


try:
    api.get_status(302292687409790976)
except tweepy.TweepError as e:
    print('None')


# In[30]:


from collections import defaultdict

# tweet_id_verified = defaultdict(list)
# tweet_id_retweet = defaultdict(list)
# cluster_density = {}
prop = {}
co=0
for i in tweet_id:
    print(i,co)
    co+=1
    try:
        info = api.get_status(i)
        prop[i] = info
#         prop[i].append(info.user.verified)
#         prop[i].append(info.retweet_count)
    except tweepy.TweepError as e:
        prop[i] = None
#         prop[i].append(False)
#         prop[i].append(0)
# for i in range(0,k):
#     co=0
#     for text in dic[i]:
#         print(i, co)
#         co+=1
# #         print(m[text])
# #         print(api.get_status(m[text]))
#         try:
#             info = api.get_status(m[text])
#             tweet_id_verified[i].append(info.user.verified)
#             tweet_id_retweet[i].append(info.retweet_count)
#         except tweepy.TweepError as e:
#             tweet_id_verified[i].append(False)
#             tweet_id_retweet[i].append(0)
#     cluster_density[i] = len(dic[i])


# In[46]:


prop = np.load('tweet_info.npy',allow_pickle='TRUE').item()


# In[39]:


from collections import defaultdict

# tweet_id_verified = defaultdict(list)
# tweet_id_retweet = defaultdict(list)
# cluster_density = {}
prop2 = {}
co=0
for i in tweet_id2:
    print(i,co)
    co+=1
    try:
        info = api.get_status(i)
        prop2[i] = info
#         prop[i].append(info.user.verified)
#         prop[i].append(info.retweet_count)
    except tweepy.TweepError as e:
        prop2[i] = None


# In[41]:


# Save
np.save('tweet_info2.npy', prop2) 

# Load
# read_dictionary = np.load('my_file.npy',allow_pickle='TRUE').item()
# print(read_dictionary['hello']) # displays "world"


# In[42]:


from collections import defaultdict

# tweet_id_verified = defaultdict(list)
# tweet_id_retweet = defaultdict(list)
# cluster_density = {}
prop3 = {}
co=0
for i in tweet_id3:
    print(i,co)
    co+=1
    try:
        info = api.get_status(i)
        prop3[i] = info
#         prop[i].append(info.user.verified)
#         prop[i].append(info.retweet_count)
    except tweepy.TweepError as e:
        prop3[i] = None


# In[43]:


np.save('tweet_info3.npy', prop3) 


# In[47]:


print(prop[398619572204355584])


# In[54]:


from collections import defaultdict

tweet_id_verified = defaultdict(list)
tweet_id_retweet = defaultdict(list)
cluster_density = {}

for i in range(0,k):
    co=0
    for text in dic[i]:
#         print(i, co)
#         co+=1
        info = prop[m[text]]
        if info is not None:
            tweet_id_verified[i].append(info.user.verified)
            tweet_id_retweet[i].append(info.retweet_count)
        else:
            tweet_id_verified[i].append(False)
            tweet_id_retweet[i].append(0)
    cluster_density[i] = len(dic[i])


# In[55]:


from collections import defaultdict

tweet_id_verified2 = defaultdict(list)
tweet_id_retweet2 = defaultdict(list)
cluster_density2 = {}

for i in range(0,k2):
    co=0
    for text in dic2[i]:
#         print(i, co)
#         co+=1
        info = prop2[m2[text]]
        if info is not None:
            tweet_id_verified2[i].append(info.user.verified)
            tweet_id_retweet2[i].append(info.retweet_count)
        else:
            tweet_id_verified2[i].append(False)
            tweet_id_retweet2[i].append(0)
    cluster_density2[i] = len(dic2[i])


# In[56]:


from collections import defaultdict

tweet_id_verified3 = defaultdict(list)
tweet_id_retweet3 = defaultdict(list)
cluster_density3 = {}

for i in range(0,k3):
    co=0
    for text in dic3[i]:
#         print(i, co)
#         co+=1
        info = prop3[m3[text]]
        if info is not None:
            tweet_id_verified3[i].append(info.user.verified)
            tweet_id_retweet3[i].append(info.retweet_count)
        else:
            tweet_id_verified3[i].append(False)
            tweet_id_retweet3[i].append(0)
    cluster_density3[i] = len(dic3[i])


# In[57]:


print(tweet_id_verified)


# In[58]:


number_of_verified = {}
number_of_retweeted = {}

for i in range(0,k):
    co=0
    co1=0
    for j in tweet_id_verified[i]:
        if j==True:
            co+=1
    for j in tweet_id_retweet:
        co1+=j
        
    number_of_verified[i] = co
    number_of_retweeted[i] = co1
    


# In[59]:


number_of_verified2 = {}
number_of_retweeted2 = {}

for i in range(0,k2):
    co=0
    co1=0
    for j in tweet_id_verified2[i]:
        if j==True:
            co+=1
    for j in tweet_id_retweet2:
        co1+=j
        
    number_of_verified2[i] = co
    number_of_retweeted2[i] = co1
    


# In[60]:


number_of_verified3 = {}
number_of_retweeted3 = {}

for i in range(0,k3):
    co=0
    co1=0
    for j in tweet_id_verified3[i]:
        if j==True:
            co+=1
    for j in tweet_id_retweet3:
        co1+=j
        
    number_of_verified3[i] = co
    number_of_retweeted3[i] = co1
    


# In[61]:


number_of_verified


# In[62]:


number_of_verified2


# In[63]:


number_of_verified3


# In[64]:


x = []
for i,j in number_of_verified.items():
#     print(j,cluster_density[i])
    x.append(j/cluster_density[i])


# In[65]:


x2 = []
for i,j in number_of_verified2.items():
#     print(j,cluster_density[i])
    x2.append(j/cluster_density2[i])


# In[66]:


x3 = []
for i,j in number_of_verified3.items():
#     print(j,cluster_density[i])
    x3.append(j/cluster_density3[i])


# In[67]:


x


# In[68]:


x2


# In[69]:


x3


# In[85]:


number_of_retweeted


# In[70]:


y = []
for i,j in number_of_retweeted.items():
#     print(j,cluster_density[i])
    y.append(j/cluster_density[i])


# In[71]:


y2 = []
for i,j in number_of_retweeted2.items():
#     print(j,cluster_density[i])
    y2.append(j/cluster_density2[i])


# In[72]:


y3 = []
for i,j in number_of_retweeted3.items():
#     print(j,cluster_density[i])
    y3.append(j/cluster_density3[i])


# In[73]:


a=[]
for i in range(0,k):
    a.append(x[i])


# In[74]:


a2=[]
for i in range(0,k2):
    a2.append(x2[i])


# In[75]:


a3=[]
for i in range(0,k3):
    a3.append(x3[i])


# In[76]:


b=[]
for i in range(0,k):
    b.append(y[i])


# In[77]:


b2=[]
for i in range(0,k2):
    b2.append(y2[i])


# In[78]:


b3=[]
for i in range(0,k3):
    b3.append(y3[i])


# In[79]:


c=[]
for i in range(0,k):
    c.append(cluster_density[i])


# In[80]:


c2=[]
for i in range(0,k2):
    c2.append(cluster_density2[i])


# In[81]:


c3=[]
for i in range(0,k3):
    c3.append(cluster_density3[i])


# In[85]:


from sklearn import preprocessing
normalized = preprocessing.normalize([a])
print("Normalized Data = ", normalized)

normalized2 = preprocessing.normalize([b])
print("Normalized Data = ", normalized2)

normalized3 = preprocessing.normalize([c])
print("Normalized Data = ", normalized3)


# In[86]:


from sklearn import preprocessing
normalized2_1 = preprocessing.normalize([a2])
print("Normalized Data = ", normalized2_1)

normalized2_2 = preprocessing.normalize([b2])
print("Normalized Data = ", normalized2_2)

normalized2_3 = preprocessing.normalize([c2])
print("Normalized Data = ", normalized2_3)


# In[87]:


from sklearn import preprocessing
normalized3_1 = preprocessing.normalize([a3])
print("Normalized Data = ", normalized3_1)

normalized3_2 = preprocessing.normalize([b3])
print("Normalized Data = ", normalized3_2)

normalized3_3 = preprocessing.normalize([c3])
print("Normalized Data = ", normalized3_3)


# In[88]:


max_verified = 0
max_retweeted = 0
max_density = 0

for i in range(0,k):
    max_verified = max(max_verified,normalized[0][i])
    max_retweeted = max(max_retweeted,normalized2[0][i])
    max_density = max(max_density,normalized3[0][i])


# In[89]:


max_verified2 = 0
max_retweeted2 = 0
max_density2 = 0

for i in range(0,k2):
    max_verified2 = max(max_verified2,normalized2_1[0][i])
    max_retweeted2 = max(max_retweeted2,normalized2_2[0][i])
    max_density2 = max(max_density2,normalized2_3[0][i])


# In[90]:


max_verified3 = 0
max_retweeted3 = 0
max_density3 = 0

for i in range(0,k3):
    max_verified3 = max(max_verified3,normalized3_1[0][i])
    max_retweeted3 = max(max_retweeted3,normalized3_2[0][i])
    max_density3 = max(max_density3,normalized3_3[0][i])


# In[91]:


max_verified, max_verified2, max_verified3


# In[ ]:





# In[76]:


alpha = [0,0.2,0.4,0.6,0.8,1.0]
beta = [0,0.2,0.4,0.6,0.8,1.0]
gamma = [0,0.2,0.4,0.6,0.8,1.0]


# In[82]:


import math
from collections import defaultdict
distance_from_maximum = defaultdict(list)
for j in alpha:
    for i in range(0,k):
        distance_from_maximum[j].append(math.sqrt(j*(max_verified-normalized[0][i])**2 + ((1-j)/2)*(max_retweeted-normalized2[0][i])**2 + ((1-j)/2)*(max_density-normalized3[0][i])**2))
print(distance_from_maximum)


# In[83]:


import math
from collections import defaultdict
distance_from_maximum_beta = defaultdict(list)
for j in beta:
    for i in range(0,k):
        distance_from_maximum_beta[j].append(math.sqrt(((1-j)/2)*(max_verified-normalized[0][i])**2 + j*(max_retweeted-normalized2[0][i])**2 + ((1-j)/2)*(max_density-normalized3[0][i])**2))
print(distance_from_maximum_beta)


# In[84]:


import math
from collections import defaultdict
distance_from_maximum_gamma = defaultdict(list)
for j in gamma:
    for i in range(0,k):
        distance_from_maximum_gamma[j].append(math.sqrt(((1-j)/2)*(max_verified-normalized[0][i])**2 + ((1-j)/2)*(max_retweeted-normalized2[0][i])**2 + j*(max_density-normalized3[0][i])**2))
print(distance_from_maximum_gamma)


# In[92]:


import math
distance_from_maximum = []
alpha = 0.5
beta = 0.1
gamma = 0.4
for i in range(0,k):
    distance_from_maximum.append(math.sqrt(alpha*(max_verified-normalized[0][i])**2 + beta*(max_retweeted-normalized2[0][i])**2 + gamma*(max_density-normalized3[0][i])**2))
print(distance_from_maximum)


# In[93]:


import math
distance_from_maximum2 = []
for i in range(0,k2):
    distance_from_maximum2.append(math.sqrt(alpha*(max_verified2-normalized2_1[0][i])**2 + beta*(max_retweeted2-normalized2_2[0][i])**2 + gamma*(max_density2-normalized2_3[0][i])**2))
print(distance_from_maximum2)


# In[94]:


import math
distance_from_maximum3 = []
for i in range(0,k3):
    distance_from_maximum3.append(math.sqrt(alpha*(max_verified3-normalized3_1[0][i])**2 + beta*(max_retweeted3-normalized3_2[0][i])**2 + gamma*(max_density3-normalized3_3[0][i])**2))
print(distance_from_maximum3)


# In[95]:


cluster = {}
for i,j in enumerate(distance_from_maximum):
    cluster[j]=i


# In[96]:


cluster2 = {}
for i,j in enumerate(distance_from_maximum2):
    cluster2[j]=i


# In[97]:


cluster3 = {}
for i,j in enumerate(distance_from_maximum3):
    cluster3[j]=i


# In[98]:


cluster


# In[99]:


distance_from_maximum.sort()
rank = {}
for i,j in enumerate(distance_from_maximum):
    rank[i]=cluster[j]


# In[100]:


distance_from_maximum2.sort()
rank2 = {}
for i,j in enumerate(distance_from_maximum2):
    rank2[i]=cluster2[j]


# In[101]:


distance_from_maximum3.sort()
rank3 = {}
for i,j in enumerate(distance_from_maximum3):
    rank3[i]=cluster3[j]


# In[102]:


rank, rank2, rank3


# In[104]:


print(dic[rank[0]])


# ## Global Ranking

# In[113]:


global_max_verified = 0
global_max_retweeted = 0
global_max_density = 0

for i in range(0,k):
    global_max_verified = max(global_max_verified,normalized[0][i])
    global_max_retweeted = max(global_max_retweeted,normalized2[0][i])
    global_max_density = max(global_max_density,normalized3[0][i])
    
for i in range(0,k2):
    global_max_verified = max(global_max_verified,normalized2_1[0][i])
    global_max_retweeted = max(global_max_retweeted,normalized2_2[0][i])
    global_max_density = max(global_max_density,normalized2_3[0][i])

for i in range(0,k3):
    global_max_verified = max(global_max_verified,normalized3_1[0][i])
    global_max_retweeted = max(global_max_retweeted,normalized3_2[0][i])
    global_max_density = max(global_max_density,normalized3_3[0][i])


# In[114]:


global_max_verified


# In[115]:


import math
global_distance_from_maximum = []
global_distance_from_maximum2 = []
global_distance_from_maximum3 = []
alpha = 0.5
beta = 0.1
gamma = 0.4
for i in range(0,k):
    global_distance_from_maximum.append(math.sqrt(alpha*(global_max_verified-normalized[0][i])**2 + beta*(global_max_retweeted-normalized2[0][i])**2 + gamma*(global_max_density-normalized3[0][i])**2))
print(global_distance_from_maximum)

for i in range(0,k2):
    global_distance_from_maximum2.append(math.sqrt(alpha*(global_max_verified-normalized2_1[0][i])**2 + beta*(global_max_retweeted-normalized2_2[0][i])**2 + gamma*(global_max_density-normalized2_3[0][i])**2))
print(global_distance_from_maximum2)

for i in range(0,k3):
    global_distance_from_maximum3.append(math.sqrt(alpha*(global_max_verified-normalized3_1[0][i])**2 + beta*(global_max_retweeted-normalized3_2[0][i])**2 + gamma*(global_max_density-normalized3_3[0][i])**2))
print(global_distance_from_maximum3)
    


# In[116]:


global_distance_from_maximum_all = [min(global_distance_from_maximum),min(global_distance_from_maximum2),min(global_distance_from_maximum3)]


# In[117]:


global_distance_from_maximum_all


# In[ ]:





# In[105]:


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
    cluster_theme.append(word_counts.most_common(5))


# In[109]:


cluster_theme = []
for i in dic[rank[0]]:
    words += i.split()

word_counts = Counter(words) #counts the number each time a word appears
cluster_theme.append(word_counts.most_common(5))


# In[110]:


cluster_theme


# In[ ]:





# In[ ]:





# In[327]:


for i in range(0,k):    
    res = {'tweets': dic[i], 'cluster': i }
    frame = pd.DataFrame(res, index = range(len(dic[i])) , columns = [ 'tweets', 'cluster'])
    frame.to_csv('K180/clustered_tweets_events'+str(i)+'.csv', index_label=False)


# ## Saving all tweets with cluster in single file 

# In[328]:


#Saving the clustering result to disk.
res = { 'rank':range(6054),'tweets': tweets, 'cluster': clusters }
frame = pd.DataFrame(res, index = range(6054) , columns = [ 'rank','tweets', 'cluster'])
frame.to_csv('clustered_tweets_events.csv', index_label=False)


# ## Analyzing Tweets Cluster wise to find K and Threshold

# ### K=100

# In[223]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[224]:


print(each_cluster)


# In[226]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[ ]:





# In[190]:


frame


# ## Find Most Common Words

# In[193]:


#Finding out the most frequent words in the clusters. 

from collections import Counter,defaultdict
cluster_theme = []
for j in range(25):
    words = []
    for i in range(6054):
        if frame.loc[i]['cluster'] == j:
            words += frame.loc[i]['tweets'].split()
            
    word_counts = Counter(words) #counts the number each time a word appears
    cluster_theme.append(word_counts.most_common(5))


# In[229]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=50

# In[258]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[259]:


print(each_cluster)


# In[260]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[261]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=80

# In[247]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[248]:


print(each_cluster)


# In[249]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[250]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=90

# In[268]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[269]:


print(each_cluster)


# In[270]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[271]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=70 

# In[278]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[279]:


print(each_cluster)


# In[280]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[281]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=60

# In[287]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[288]:


print(each_cluster)


# In[289]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[292]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=200

# In[299]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[300]:


print(each_cluster)


# In[301]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[302]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=150

# In[309]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[310]:


print(each_cluster)


# In[311]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[312]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=130

# In[319]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[320]:


print(each_cluster)


# In[321]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[322]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ### K=180

# In[329]:


each_cluster=[]
cluster_no=[]
for i in range(0,k):
    cluster_no.append(i)
    each_cluster.append(len(dic[i]))


# In[330]:


print(each_cluster)


# In[331]:


fig = plt.figure(figsize = (10, 5))
 
plt.bar(cluster_no, each_cluster, color ='red', width = 0.4)
 
plt.xlabel("Cluster Number")
plt.ylabel("Number of Tweets")
plt.title("Tweets Per Cluster")
plt.show()


# In[332]:


print ('Cluster_Nos   No. of tweets in the cluster')
frame['cluster'].value_counts()


# ## Elbow Method

# In[334]:


from sklearn import metrics
from scipy.spatial.distance import cdist


# In[335]:


distortions = []
inertias = []
mapping1 = {}
mapping2 = {}
K = range(50,70)
 
for k in K:
    # Building and fitting the model
    km = KMeans(n_clusters=k)
    km.fit(tfidf_matrix)
 
    distortions.append(sum(np.min(cdist(tfidf_matrix, km.cluster_centers_,'euclidean'), axis=1)) / tfidf_matrix.shape[0])
    inertias.append(km.inertia_)
 
    mapping1[k] = sum(np.min(cdist(tfidf_matrix, km.cluster_centers_,'euclidean'), axis=1)) / tfidf_matrix.shape[0]
    mapping2[k] = km.inertia_


# In[337]:


k = range(50, 100)
cluster_errors=[]
for num_clusters in k:
    km = KMeans(num_clusters)
    km.fit(tfidf_matrix)
    cluster_errors.append(km.inertia_)


# In[338]:


clusters_df = pd.DataFrame({"k":k, "cluster_errors": cluster_errors})

plt.figure(figsize=(12,6))
plt.plot( clusters_df.k, clusters_df.cluster_errors, marker = "o")


# In[340]:





# In[ ]:




