#!/usr/bin/env python
# coding: utf-8

# In[6]:


get_ipython().system('pip install nltk')

# always do conda install


# In[2]:


import matplotlib.pyplot as plt
import os
import re
import shutil
import urllib.request
import zipfile
import string
import tensorflow as tf
from tensorflow.keras import regularizers

from tensorflow.keras import layers
from tensorflow.keras import losses

from collections import Counter

import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from tensorflow.keras import preprocessing
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

import pydot
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
from nltk.stem.snowball import SnowballStemmer
stemmer = SnowballStemmer("english")
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
from sklearn.feature_extraction.text import TfidfVectorizer
nltk.download('punkt')

nltk.download('averaged_perceptron_tagger')
nltk.download('gutenberg')

from keras.utils import to_categorical
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


from keras.models import Sequential
from keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout, LSTM, MaxPooling1D

from sklearn import svm
from sklearn .svm import SVC
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.pipeline import Pipeline

from textrazor import TextRazor


# In[2]:


print(tf.__version__)


# In[3]:


if tf.test.gpu_device_name(): 
    print('Default GPU Device:{}'.format(tf.test.gpu_device_name()))

else:
    print("Please install GPU version of TF")


# In[4]:


def remove_emoji(text):
    emoji_pattern = re.compile("["
                           u"\U0001F600-\U0001F64F"  # emoticons
                           u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                           u"\U0001F680-\U0001F6FF"  # transport & map symbols
                           u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
                           u"\U00002702-\U000027B0"
                           u"\U000024C2-\U0001F251"
                           "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)


# ## Tweets Analysis

# In[5]:


df=[]
df.append(pd.read_csv('2013_West_Texas_explosion-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Typhoon_Yolanda-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Spain_train_crash-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Singapore_haze-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Savar_building_collapse-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Sardinia_floods-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Russia_meteor-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Queensland_floods-tweets_labeled.csv'))
df.append(pd.read_csv('2013_NY_train_crash-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Manila_floods-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Lac_Megantic_train_crash-tweets_labeled.csv'))
df.append(pd.read_csv('2013_LA_airport_shootings-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Glasgow_helicopter_crash-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Colorado_floods-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Brazil_nightclub_fire-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Boston_bombings-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Bohol_earthquake-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Australia_bushfire-tweets_labeled.csv'))
df.append(pd.read_csv('2013_Alberta_floods-tweets_labeled.csv'))
df.append(pd.read_csv('2012_Venezuela_refinery-tweets_labeled.csv'))    #explosion  language?
df.append(pd.read_csv('2012_Typhoon_Pablo-tweets_labeled.csv'))
df.append(pd.read_csv('2012_Philipinnes_floods-tweets_labeled.csv'))
df.append(pd.read_csv('2012_Italy_earthquakes-tweets_labeled.csv'))
df.append(pd.read_csv('2012_Guatemala_earthquake-tweets_labeled.csv'))
df.append(pd.read_csv('2012_Costa_Rica_earthquake-tweets_labeled.csv'))
df.append(pd.read_csv('2012_Colorado_wildfires-tweets_labeled.csv'))


# In[6]:


frame = [df[0],df[19]]
explosion = pd.concat(frame, ignore_index=True)

frame1 = [df[1],df[20]]
typhoon = pd.concat(frame1, ignore_index=True)

frame2 = [df[2],df[8],df[10]]
train_crash = pd.concat(frame2, ignore_index=True)

frame3 = [df[5],df[7],df[9],df[13],df[18],df[21]]
floods = pd.concat(frame3, ignore_index=True)

haze = df[3]
building_collapse = df[4]
helicopter_crash = df[12]
shooting = df[11]
bombing = df[15]
meteor = df[6]

frame4 = [df[16],df[22],df[23],df[24]]
earthquake = pd.concat(frame4, ignore_index=True)

frame5 = [df[14],df[17],df[25]]
fire = pd.concat(frame5, ignore_index=True)


# In[7]:


df = [explosion,typhoon,train_crash,floods,haze,building_collapse,helicopter_crash,shooting,bombing,meteor,earthquake,fire]


# In[8]:


classes = ['explosion','typhoon','train_crash','floods','haze','building_collapse','helicopter_crash','shooting','bombing','meteor','earthquake','fire']


# In[9]:


df[0]


# In[10]:


print(df[0].head())


# In[11]:


df[0].columns


# In[12]:


for i in range(len(df)):
    df[i][' Tweet Text'] = df[i][' Tweet Text'].apply(remove_emoji)


# In[13]:


for i in range(len(df)):
    df[i][' Event Type'] = classes[i]


# In[14]:


df[0]


# In[16]:


# tweets = []
sample={'tweets' : [], 'classes' : []}
tweet_id = []
for _ in range(len(df)):
    for i in range(df[_].shape[0]):
        if (df[_].loc[i][' Tweet Text'] == df[_].loc[i][' Tweet Text']) and (df[_].loc[i][' Informativeness'] != "Not related" and df[_].loc[i][' Informativeness'] != "Not applicable"):
            sample['tweets'].append(df[_].loc[i][' Tweet Text'])
            sample['classes'].append(df[_].loc[i][' Event Type'])
            tweet_id.append(df[_].loc[i]['Tweet ID'])
            


# In[17]:


print(sample['classes'])


# In[18]:


print(len(sample['tweets']))


# In[161]:


sample['tweets']


# In[162]:


print(sample['tweets'][30])


# In[163]:


df_alltweets=pd.DataFrame(sample)
df_alltweets.to_csv('Tweet_Dataset_All.csv')


# In[164]:


print(len(sample['classes']))


# ##  Remove URL and @

# In[133]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    #url
    remove_url = []
    remove_rate = []
#     print(i)
    remove_url = re.findall("http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+\"]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))*", (v))
    #@
#     remove_dot = re.findall("[.].+", (v))
#     remove_rate = re.findall('@\w+[:," ",")"]',(v))
    remove_rate = re.findall('@[A-Za-z0-9:)_-]+',(v))

#     print(remove_url,remove_rate)
    for text in v.split():
#         text2=text
#         print(text+"1")
        if text not in remove_url and text not in remove_rate:
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
    sample['tweets'][i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# In[149]:


for i,v in enumerate(sample['tweets']):
    if "@" in v:
        print(i,v)


# ## Remove @ with ",.,words in start

# In[142]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    remove_rate = []
    #@
    remove_rate = '@[A-Za-z0-9:)_-]+'

#     print(remove_rate)
    sample['tweets'][i] = re.sub(remove_rate, '', sample['tweets'][i])
#     for text in v.split():
# #         text2=text
# #         print(text+"1")
#         if text not in remove_url and text not in remove_rate:
#             new_tweet.append(text)
#     new_tweet = ' '.join(new_tweet)
#     sample['tweets'][i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# In[148]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    remove_rate = []
#     print(i)
    #@
#     remove_dot = re.findall("[.].+", (v))
    remove_rate = re.findall('@[.]+',(v))
#     print(remove_rate)
    for text in v.split():
#         text2=text
#         if (text[:-1] in remove_url):
#             print(text)
        if text[:-1] not in remove_url and text not in remove_rate:
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
    sample['tweets'][i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# In[151]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    remove_rate = []
#     print(i)
    #@
#     remove_dot = re.findall("[.].+", (v))
    remove_rate = '\\.{2,}'
    sample['tweets'][i] = re.sub(remove_rate,' ', sample['tweets'][i])
#     print(remove_rate)
#     for text in v.split():
# #         text2=text
# #         if (text[:-1] in remove_url):
# #             print(text)
#         if text[:-1] not in remove_url and text not in remove_rate:
#             new_tweet.append(text)
#     new_tweet = ' '.join(new_tweet)
#     sample['tweets'][i] = new_tweet
    
# print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
# for v in sample['tweets']:
#     print (v)


# In[152]:


for v in sample['tweets']:
    print (v)


# ##  Removing URL with " in end

# In[27]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    #url
    remove_url = []
    remove_rate = []
#     print(i)
    remove_url = re.findall("http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+\"]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))*", (v))
    #@
#     remove_dot = re.findall("[.].+", (v))
    remove_rate = re.findall('@\w+[:," ",")"]',(v))
#     print(remove_url)
    for text in v.split():
#         text2=text
#         if (text[:-1] in remove_url):
#             print(text)
        if text[:-1] not in remove_url and text not in remove_rate:
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
    sample['tweets'][i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# ## Remove only http:

# In[69]:


# combined=""
for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    #url
    remove_url = []
    remove_rate = []
#     remove_url = re.findall("http[s]?[:[//].]*", (v))
#     remove_url = re.findall("http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+\"]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))*", (v))
#     print(type(remove_url))
    for text in v.split():
        if "http" not in text:
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
    
    sample['tweets'][i] = new_tweet

print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# In[70]:


print(sample['tweets'][2748])


# In[71]:


for i,v in enumerate(sample['tweets']):
    if "http" in v:
        print(i,v)


# In[82]:


# for i,v in enumerate(sample['tweets']):
#     remove_dot=[]
#     remove_dot = re.findall("[.+]+", (v))
#     print(remove_dot)


# In[153]:


sample['tweets'][877]


# In[154]:


df_test = pd.DataFrame(sample)


# In[155]:


print(df_test)


# In[156]:


df_test.to_csv('tweets_without_url.csv')


# In[157]:


df_test.to_csv('tweets_without_url_@.csv')


# In[111]:


df_test


# In[165]:


# tweets = []
sample={'tweets' : [], 'classes' : []}
for i in range(df_test.shape[0]):
    if (df_test.loc[i]['tweets'] == df_test.loc[i]['tweets']):
        sample['tweets'].append(df_test.loc[i]['tweets'])
        sample['classes'].append(df_test.loc[i]['classes'])


# In[166]:


sample


# ## Remove Stopwords 

# In[167]:


temp=sample


# In[168]:


temp


# In[169]:


stopword_list = set(stopwords.words('english'))
print(stopword_list)
print(len(stopword_list))


# In[170]:


#Stopwords removal-Round-1
for i,tweet in enumerate(temp['tweets']):
    write_tweet = []
    words = re.findall(r'\w+',tweet)
#     print(words)
    for text in words:
        text = text.lower()
        if text not in stopword_list:
            write_tweet.append(text)
    write_tweet = ' '.join(write_tweet)
    temp['tweets'][i] = write_tweet

# print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for text in temp['tweets']:
    print (text)


# In[172]:


#Adding new stopwords after analyzing the tweets above.
for text in ['Um','UM',':(',':-(',':/','Un','b','@','amp','rt','cc','lolz',"i've",'the','to','a','of','in','on','is','and','i','-','it','wrt','wtb','wtf','wow','aahh','aarrgghh','abt','ad','add','adds','aft','ago','ask','ate','bcos','bcoz','bai','bed','bit','biz','blah','bleh','bless','blk','blog','bro','btw','bye','byebye','byee','call','calls','cna','com','cos','cost','costs','coz','cuz','de','dear','dis','doc','dr','eh','emo','emos','esp','fml','frm','ftl','ftw','fu','fuck','fucks','fwah','g2g','gd','gg','gigs','gimme','give','goodbye','goodnight','got','gotta','grats','gratz','gtfo','gtg','haa','haha','hahaha','hdb','hav','hee','heh','hehe','hehehe','hello','hey','hi','hmm','ho','hohoho','http','https','huge','huh','huhu','huhuhu','idea','ideas','idiot','idiots','idk','iirc','im','imho','imo','info','ini','insta','instagram','irl','ish','justwit','juz','kthx','kthxbai','kyou','laa','laaa','lah','lawl','leavg','leh','lfg','lfm','ll','lmao','lmfao','lnks','lol','lols','lotta','ltd','luv','ly','mee','meh','mini','mins','mph','mrt','msg','msgs','muahahahahaha','nb','neato','nite','nvr','nw','ohayo','omfg','omfgwtf','omg','omgwtfbbq','omw','org','pf','phew','pls','plz','plzz','pm','pmsing','ppl','pre','pro','prolly','psd','pte','pwm','pwned','qfmft','qft','rawr','rawrr','rtz','shld','sms','soba','sq','sqft','sqm','srsly','stfu','stks','su','suck','sucked','sucks','suckz','sux','swf','tart','tat','tbh','tbl','teehee','tel','tgif','thk','thks','tht','wth','wts','wtt','www','xs','ya','yaah','yah','yahh','yar','yay','yea','yeah','yeahh','yeh','yhoo','ymmv','youre','yr','yum','yummy','yumyum','yw','zomg','zz','zzz','mt','rt_com']:
    stopword_list.add(text) 


# In[ ]:





# In[173]:


len(stopword_list)


# In[174]:


##Stopwords removal-Round-2
for i,tweet in enumerate(temp['tweets']):
    write_tweet = []
    words = re.findall(r'\w+',tweet)
#     print(words)
    for text in words:
        text = text.lower()
        if text not in stopword_list:
            write_tweet.append(text)
    write_tweet = ' '.join(write_tweet)
    temp['tweets'][i] = write_tweet

print(len(temp['tweets']))
# print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for text in temp['tweets']:
    print (text)


# ## Saving tweets without stopwords 

# In[175]:


df_test1 = pd.DataFrame(temp)


# In[176]:


df_test1.to_csv('tweets_without_stopwords.csv')
# df_test1.to_csv('tweets_without_stopwords_after_@_remove.csv')


# ## Read File and add tweet_id to it for account verification

# In[34]:


df_test1 = pd.read_csv('tweets_without_stopwords_after_@_remove.csv')
print(df_test1)


# In[35]:


df_test1 = df_test1.drop('Unnamed: 0', axis=1)


# In[36]:


df_test1


# In[44]:


sample={'tweets' : [], 'classes' : []}
tweets2 = []
for i in range(df_test1.shape[0]):
    if (df_test1.loc[i]['tweets'] == df_test1.loc[i]['tweets']):
        sample['tweets'].append(df_test1.loc[i]['tweets'])
        tweets2.append(df_test1.loc[i]['tweets'])
        sample['classes'].append(df_test1.loc[i]['classes'])


# In[45]:


sample['tweet_id'] = tweet_id


# In[46]:


df_test1 = pd.DataFrame(sample)
df_test1


# In[47]:


temp = list(set(tweets2))


# In[48]:


len(temp)


# 

# In[ ]:





# ## Remove Duplicates

# In[177]:


#Removing duplicate tweets i.e. Retweets removed.
# tweets_1=temp['tweets']
# tweet_duplicates = list(set(tweets_1))


# In[49]:


print(df_test1)


# In[50]:


# df_test1.drop_duplicates?


# In[51]:


df_test2=df_test1.drop_duplicates(subset=['tweets', 'classes'], keep="first")
df_test2_ind=df_test2.reset_index(drop=True)
df_test2=df_test2_ind


# In[52]:


print(df_test2)


# In[70]:


sample={'tweets' : [], 'classes' : [], 'tweet_id': []}

for i in range(df_test2.shape[0]):
    if (df_test2.loc[i]['tweets'] == df_test2.loc[i]['tweets']):
        sample['tweets'].append(df_test2.loc[i]['tweets'])
        sample['classes'].append(df_test2.loc[i]['classes'])
        sample['tweet_id'].append(df_test2.loc[i]['tweet_id'])


# In[71]:


print(len(sample['tweets']))


# In[72]:


sample


# ## Removing Non-English characters

# In[73]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    
    remove_nonasc = []
    remove_nonasc = re.findall("[^\u0000-\u05C0\u2100-\u214F]+", v)
    
#     print(i,remove_nonasc)
    for text in v.split():
#         text2=text
#         if (text[:-1] in remove_url):
#             print(text)
        if text not in remove_nonasc:
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
    sample['tweets'][i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# ## Removing non-ascii characters

# In[74]:


for i,v in enumerate(sample['tweets']):     
    new_tweet = []
    
#     remove_nonasc = []
#     remove_nonasc = re.findall("[^\u0000-\u05C0\u2100-\u214F]+", v)
    
#     print(i,remove_nonasc)
    for text in v.split():
#         text2=text
#         if (text[:-1] in remove_url):
#             print(text)
        if text.isascii():
            new_tweet.append(text)
    new_tweet = ' '.join(new_tweet)
#     print(new_tweet)
    sample['tweets'][i] = new_tweet
    
print("Printing first 50/(maximum 140 characters) of first all tweets from dataset:")
for v in sample['tweets']:
    print (v)


# In[75]:


sample['tweets'][6716]


# ## Saving tweets without duplicates

# In[64]:


df_test2


# In[214]:





# In[ ]:





# In[65]:


df_test2.to_csv('tweets_without_duplicates.csv')
# df_test2.to_csv('tweets_without_duplicates_after_@_remove.csv')
# df_test2.to_csv('tweets_without_duplicates_with_tweet_id.csv')


# ## Saving tweets without non-english characters

# In[66]:


df_test5=pd.DataFrame(sample)
df_test5.to_csv('tweets_without_noneng.csv')


# ## Stemming

# In[67]:


for i,tweet in enumerate(sample['tweets']):
    write_tweet = []
    for text in tweet.split():
        words = re.findall(r'\w+',text)
        for word in words:
            write_tweet.append(stemmer.stem(word))
    sample['tweets'][i] = ' '.join(write_tweet)
    
print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for each in sample['tweets']:
    print (each)


# ## Lemmatization

# In[76]:


sample


# In[77]:


wordnet_lemmatizer = WordNetLemmatizer()
# wordnet_lemmatizer.lemmatize(sentence)
for i,tweet in enumerate(sample['tweets']):
    write_tweet = []
    for text in tweet.split():
        words = re.findall(r'\w+',text)
        for word in words:
            write_tweet.append(wordnet_lemmatizer.lemmatize(word))
    sample['tweets'][i] = ' '.join(write_tweet)
    
print("Printing first 50/(maximum 140 characters) of all tweets from dataset:")
for each in sample['tweets']:
    print (each)


# ## Saving tweets after lemmatization only

# In[78]:


df_test4 = pd.DataFrame(sample)


# In[79]:


df_test4.to_csv('tweets_after_lemmatization.csv')


# ## Saving tweets after Stemming and Lemmatization

# In[191]:


df_test3 = pd.DataFrame(sample)


# In[192]:


df_test3.to_csv('tweets_after_lemmatization_stemming.csv')


# ## Stemming and lemmatization do or not? as explosion -> explos And CNN how? And Other models? And split?? after tfidf or earlier?? 

# In[80]:


df_test4.classes.value_counts().plot(kind='bar')


# ## Splitting dataset(only lemmatization) into training and testing

# In[28]:


df_test4 = pd.read_csv('tweets_after_lemmatization.csv')


# In[82]:


sample


# In[83]:


classes


# In[84]:


Natural_Disaster = ['typhoon','floods','meteor','earthquake']
ManMade_Disaster = ['explosion','haze','shooting','bombing','building_collapse']
Accidents = ['helicopter_crash','train_crash','fire']


# In[90]:


for i,j in enumerate(sample['classes']):
#     print(i,j in ManMade_Disaster)
    if j in Natural_Disaster:
        sample['classes'][i] = 'Natural_Disaster'
    elif j in ManMade_Disaster:
        sample['classes'][i] = 'ManMade_Disaster'
    elif j in Accidents:
        sample['classes'][i] = 'Accidents'


# In[199]:


sample_natural = {'tweets': [], 'classes': [], 'tweet_id': []}
sample_manmade = {'tweets': [], 'classes': [], 'tweet_id': []}
sample_accident = {'tweets': [], 'classes': [], 'tweet_id': []}

for i,j in enumerate(sample['classes']):
    
    if j == 'Natural_Disaster':
        sample_natural['tweets'].append(sample['tweets'][i])
        sample_natural['classes'].append(sample['classes'][i])
        sample_natural['tweet_id'].append(sample['tweet_id'][i])
    if j == 'ManMade_Disaster':
        sample_manmade['tweets'].append(sample['tweets'][i])
        sample_manmade['classes'].append(sample['classes'][i])
        sample_manmade['tweet_id'].append(sample['tweet_id'][i])
    if j == 'Accidents':
        sample_accident['tweets'].append(sample['tweets'][i])
        sample_accident['classes'].append(sample['classes'][i])
        sample_accident['tweet_id'].append(sample['tweet_id'][i])


# In[201]:


sample_natural


# In[202]:


df_natural = pd.DataFrame(sample_natural)
df_manmade = pd.DataFrame(sample_manmade)
df_accident = pd.DataFrame(sample_accident)


# In[204]:


df_natural.to_csv('Natural_Disaster.csv')
df_manmade.to_csv('ManMade_Disaster.csv')
df_accident.to_csv('Accidents_Disaster.csv')


# In[43]:


# print(len(sample_natural))
# print(len(sample_manmade))
# print(len(sample_accident))


# In[92]:


sample


# In[93]:


df_with_NewLabels = pd.DataFrame(sample)


# In[94]:


df_test4 = df_with_NewLabels


# In[95]:


df_test4


# In[30]:


df_test4 = df_test4.drop('Unnamed: 0', axis=1)


# In[96]:


df_test6 = df_test4.sample(frac=1).reset_index(drop=True)


# In[97]:


df_test6


# In[98]:


train, test = train_test_split(df_test6, test_size=0.3)


# In[99]:


train


# In[100]:


test


# In[101]:


train = train.reset_index(drop = True)
test = test.reset_index(drop = True)


# In[102]:


train


# In[103]:


test


# In[104]:


train.to_csv('train_dataset.csv')
test.to_csv('test_dataset.csv')


# In[9]:


train = pd.read_csv('train_dataset_with_tweet_id.csv')
test = pd.read_csv('test_dataset_with_tweet_id.csv')


# In[10]:


train['classes'].value_counts()


# In[11]:


test['classes'].value_counts()


# In[12]:


train = train.dropna()
test = test.dropna()


# In[13]:


X_train = train.tweets
y_train = train.classes

X_test = test.tweets
y_test = test.classes


# In[14]:


X_train


# In[15]:


X_test


# In[16]:


encoding = {'Natural_Disaster' : 0, 'ManMade_Disaster': 1, 'Accidents': 2}
y_train = [encoding[text] for text in train.classes]
y_test = [encoding[text] for text in test.classes]


# In[17]:


# encoding = {'floods' : 0, 'earthquake': 1, 'fire': 2, 'train_crash': 3, 'explosion': 4, 'typhoon': 5, 'bombing': 6, 'meteor': 7, 
#            'shooting': 8, 'building_collapse': 9, 'helicopter_crash': 10, 'haze': 11}
# y_train = [encoding[text] for text in train.classes]
# y_test = [encoding[text] for text in test.classes]


# In[18]:


y_train


# In[19]:


train.classes


# In[20]:


type(X_train)


# In[21]:


y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

y_train


# In[22]:


def tokenize_and_stem(text):
    tokens = [word for sent in nltk.sent_tokenize(text) for word in nltk.word_tokenize(sent)]
    filtered_tokens = []
    
    for token in tokens:
        if re.search('[a-zA-Z]', token):
            filtered_tokens.append(token)
#     stems = [stemmer.stem(t) for t in filtered_tokens]
#     return stems
    return filtered_tokens


# ## Check Null

# In[23]:


x=X_train.isnull()
for i,v in enumerate(x):
    if v is True:
        print(i)


# ## Word Embedding Matrix

# In[24]:


frame = [train, test]
df_test6 = pd.concat(frame)


# In[25]:


df_test7 = df_test6.dropna()


# In[26]:


texts = [text for text in df_test7.tweets]

texts_train = [text for text in X_train]
texts_test = [text for text in X_test]


# In[27]:


len(texts)


# In[28]:


texts_train


# In[29]:


maxx = 0
for i in texts:
    co = 0
    for text in i:
        co += 1
    maxx = max(maxx, co)


# In[30]:


print(maxx)


# In[31]:


# Number of dimensions for word embedding
embed_num_dims = 300

# Max input length (max number of words) 
max_seq_len = 150


# In[ ]:





# In[32]:


tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)

sequence_train = tokenizer.texts_to_sequences(texts_train)
sequence_test = tokenizer.texts_to_sequences(texts_test)

index_of_words = tokenizer.word_index

# vacab size is number of unique words + reserved 0 index for padding
vocab_size = len(index_of_words) + 1

print('Number of unique words: {}'.format(len(index_of_words)))


# # Checking via cluster summary( After above jump to continue)

# In[64]:


df_new = pd.read_csv('cluster_words.csv')


# In[4]:


# df_new = pd.read_csv('cluster_words2.csv')


# In[65]:


cluster_summary = []
for i in df_new['0']:
    cluster_summary.append(i)


# In[66]:


cluster_summary[1]


# In[67]:


cluster_summary


# In[68]:


sequence_test1 = tokenizer.texts_to_sequences(cluster_summary)


# In[69]:


sequence_test1


# In[70]:


X_test_pad1 = pad_sequences(sequence_test1, maxlen = max_seq_len )


# In[36]:


cnn = tf.keras.models.load_model('model1')


# In[71]:


cnn.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['acc'])


classes = cnn.predict_classes(X_test_pad1)

# print(classes)


# In[38]:


Natural_Disaster = ['typhoon','floods','meteor','earthquake']
ManMade_Disaster = ['explosion','haze','shooting','bombing','building_collapse']
Accidents = ['helicopter_crash','train_crash','fire']


# In[72]:


classes


# In[41]:


cluster_summary


# In[50]:


df_new2 = pd.read_csv('cluster_words1.csv')

cluster_summary2 = []
for i in df_new2['0']:
    cluster_summary2.append(i)
    
sequence_test2 = tokenizer.texts_to_sequences(cluster_summary2)

X_test_pad2 = pad_sequences(sequence_test2, maxlen = max_seq_len)


# In[54]:


cluster_summary2


# In[51]:


cnn.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['acc'])


classes2 = cnn.predict_classes(X_test_pad2)


# In[53]:


print(classes2)


# In[42]:


df_compare = {}
for i in range(0,15):
    df_compare[i] = pd.read_csv('K15/clustered_tweets_events'+str(i)+'.csv')


# In[115]:


df_compare2 = {}
for i in range(0,10):
    df_compare2[i] = pd.read_csv('K10_1/clustered_tweets_events'+str(i)+'.csv')


# In[ ]:


df_compare = {}
for i in range(0,25):
    df_compare[i] = pd.read_csv('K25/clustered_tweets_events'+str(i)+'.csv')


# In[43]:


df_compare


# In[44]:


from collections import defaultdict
tweets = defaultdict(list)
for j in range(0,15):
    for i in range(df_compare[j].shape[0]):
        if (df_compare[j].loc[i]['tweets'] == df_compare[j].loc[i]['tweets']):
            tweets[j].append(df_compare[j].loc[i]['tweets'])


# In[ ]:


from collections import defaultdict
tweets = defaultdict(list)
for j in range(0,25):
    for i in range(df_compare[j].shape[0]):
        if (df_compare[j].loc[i]['tweets'] == df_compare[j].loc[i]['tweets']):
            tweets[j].append(df_compare[j].loc[i]['tweets'])


# In[116]:


from collections import defaultdict
tweets2 = defaultdict(list)
for j in range(0,10):
    for i in range(df_compare2[j].shape[0]):
        if (df_compare2[j].loc[i]['tweets'] == df_compare2[j].loc[i]['tweets']):
            tweets2[j].append(df_compare2[j].loc[i]['tweets'])


# In[45]:


classes_list = defaultdict(list)
for i in range(0,15):
    sequence_test3 = tokenizer.texts_to_sequences(tweets[i])
    X_test_pad3 = pad_sequences(sequence_test3, maxlen = max_seq_len)
    classes3 = cnn.predict_classes(X_test_pad3)
    classes_list[i] = classes3


# In[ ]:


classes_list = defaultdict(list)
for i in range(0,25):
    sequence_test3 = tokenizer.texts_to_sequences(tweets[i])
    X_test_pad3 = pad_sequences(sequence_test3, maxlen = max_seq_len)
    classes3 = cnn.predict_classes(X_test_pad3)
    classes_list[i] = classes3


# In[117]:


classes_list2 = defaultdict(list)
for i in range(0,10):
    sequence_test3 = tokenizer.texts_to_sequences(tweets2[i])
    X_test_pad3 = pad_sequences(sequence_test3, maxlen = max_seq_len)
    classes3 = cnn.predict_classes(X_test_pad3)
    classes_list2[i] = classes3


# In[46]:


classes_list


# In[47]:


count = defaultdict(list)
for i in range(0,15):
    co,co1,co2 = 0,0,0
    for j in classes_list[i]:
#         print(j)
        if(j==0):
            co+=1
        elif j==1:
            co1+=1
        else:
            co2+=1
    count[i].append(co)
    count[i].append(co1)
    count[i].append(co2)


# In[ ]:


count = defaultdict(list)
for i in range(0,25):
    co,co1,co2 = 0,0,0
    for j in classes_list[i]:
#         print(j)
        if(j==0):
            co+=1
        elif j==1:
            co1+=1
        else:
            co2+=1
    count[i].append(co)
    count[i].append(co1)
    count[i].append(co2)


# In[118]:


count2 = defaultdict(list)
for i in range(0,10):
    co,co1,co2 = 0,0,0
    for j in classes_list2[i]:
#         print(j)
        if(j==0):
            co+=1
        elif j==1:
            co1+=1
        else:
            co2+=1
    count2[i].append(co)
    count2[i].append(co1)
    count2[i].append(co2)


# In[48]:


print(count)


# In[49]:


lis = []
for i in range(0,15):
    lis.append(count[i].index(max(count[i])))


# In[ ]:


lis = []
for i in range(0,25):
    lis.append(count[i].index(max(count[i])))


# In[119]:


lis2 = []
for i in range(0,10):
    lis2.append(count2[i].index(max(count2[i])))


# In[50]:


lis


# In[73]:


classes != lis


# In[74]:


co=0
for i in classes == lis:
    if(i == True):
        co+=1


print(co/len(classes))


# In[121]:


co=0
for i in classes2 == lis2:
    if(i == True):
        co+=1

print(co)
print(co/len(classes2))


# In[122]:


print(classes2)
print(lis2)


# # Continued ....

# In[27]:


X_train_pad = pad_sequences(sequence_train, maxlen = max_seq_len )
X_test_pad = pad_sequences(sequence_test, maxlen = max_seq_len )

X_train_pad


# In[28]:


index_of_words


# In[29]:


def create_embedding_matrix(filepath, word_index, embedding_dim):
    vocab_size = len(word_index) + 1  # Adding again 1 because of reserved 0 index
    embedding_matrix = np.zeros((vocab_size, embedding_dim))
#     co=0
    with open(filepath, encoding="utf8") as f:
        for line in f:
#             if(co==0):
#                 print(line)
            word, *vector = line.split()
#             co+=1
            if word in word_index:
                idx = word_index[word] 
                embedding_matrix[idx] = np.array(
                    vector, dtype=np.float32)[:embedding_dim]
    return embedding_matrix


# In[30]:


fname = 'embeddings/wiki-news-300d-1M.vec'

if not os.path.isfile(fname):
    print('Downloading word vectors...')
    urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip',
                              'wiki-news-300d-1M.vec.zip')
    print('Unzipping...')
    with zipfile.ZipFile('wiki-news-300d-1M.vec.zip', 'r') as zip_ref:
        zip_ref.extractall('embeddings')
    print('done.')
    
    os.remove('wiki-news-300d-1M.vec.zip')


# In[31]:


embedd_matrix = create_embedding_matrix(fname, index_of_words, embed_num_dims)
embedd_matrix.shape


# In[32]:


# Inspect unseen words
new_words = 0

for word in index_of_words:
    entry = embedd_matrix[index_of_words[word]]
    if all(v == 0 for v in entry):
        new_words = new_words + 1

print('Words found in wiki vocab: ' + str(len(index_of_words) - new_words))
print('New words found: ' + str(new_words))


# ## Emedding Layer

# In[33]:


# Embedding layer before the actaul CNN 
embedd_layer = Embedding(vocab_size,
                         embed_num_dims,
                         input_length = max_seq_len,
                         weights = [embedd_matrix],
                         trainable=False)


# ## CNN

# In[192]:


# Convolution
kernel_size = 3
filters = 32

model1 = Sequential()
model1.add(embedd_layer)
model1.add(Conv1D(filters, kernel_size, activation='relu'))
model1.add(GlobalMaxPooling1D())
model1.add(Dropout(0.3))
model1.add(Dense(3, activation = 'softmax'))
model1.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])


# In[193]:


model1.summary()


# In[194]:


model1.fit(X_train_pad, y_train, validation_data=(X_test_pad, y_test), epochs = 50)


# In[ ]:


model1.evaluate(X_test_pad, y_test)


# In[ ]:


# Get training and test loss histories
training_loss = history.history['loss']
test_loss = history.history['val_loss']

# Create count of the number of epochs
epoch_count = range(1, len(training_loss) + 1)

# Visualize loss history
plt.plot(epoch_count, training_loss, 'r--')
plt.plot(epoch_count, test_loss, 'b-')
plt.legend(['Training Loss', 'Test Loss'])
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show();


# In[ ]:





# In[ ]:





# In[ ]:





# ## LSTM

# In[140]:


# Convolution
kernel_size = 3
filters = 32

model = Sequential()
model.add(embedd_layer)
model.add(LSTM(filters))
model.add(Dropout(0.3))
model.add(Dense(3, activation = 'softmax'))
model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])


# In[141]:


model.summary()


# In[142]:


model.fit(X_train_pad, y_train, validation_data=(X_test_pad, y_test), epochs = 50)


# In[38]:


# from keras.layers import MaxPooling1D


# In[39]:


# Convolution
kernel_size = 3
filters = 32

model2 = Sequential()
model2.add(embedd_layer)
model2.add(Conv1D(filters, kernel_size, activation='relu'))
model2.add(MaxPooling1D(pool_size=2))
model2.add(LSTM(filters))
model2.add(Dropout(0.3))
model2.add(Dense(3, activation = 'softmax'))
model2.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])


# In[41]:


model2.summary()


# In[42]:


model2.fit(X_train_pad, y_train, validation_data=(X_test_pad, y_test), epochs = 50)


# In[ ]:


Hassan et al.’s [25] approach is inspired by Kim's [11] framework and replaces the max-pooling layer after the convolutional one with a bi-directional long short-term memory (LSTM) module [26], which is a type of RNN with additional gating parameters that control the relative contributions of the current input versus inputs from previous time steps to stabilize model training. Hassan et al.’s [25] use of an LSTM allows their model to take as input tweets of arbitrary length and to capture distant semantic dependencies in sentences. Their model slightly outperforms Kim's CNN [11] on the Stanford Sentiment Treebank dataset [27] in both fine-grained and binary classification accuracy.


# ## SVM

# ### Tf Idf Vector

# In[143]:


df_test7 = df_test6.dropna()
texts = df_test7.tweets
classes = df_test7.classes


# In[ ]:





# In[149]:


X, y = df_test7['tweets'].tolist(), df_test7['classes'].tolist()


# In[150]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30)


# In[151]:


encoding = {'Natural_Disaster' : 0, 'ManMade_Disaster': 1, 'Accidents': 2}
y_train = [encoding[text] for text in y_train]
y_test = [encoding[text] for text in y_test]


# In[93]:


# encoding = {'floods' : 0, 'earthquake': 1, 'fire': 2, 'train_crash': 3, 'explosion': 4, 'typhoon': 5, 'bombing': 6, 'meteor': 7, 
#            'shooting': 8, 'building_collapse': 9, 'helicopter_crash': 10, 'haze': 11}
# y_train = [encoding[text] for text in y_train]
# y_test = [encoding[text] for text in y_test]


# In[152]:




#Use pipeline to carry out steps in sequence with a single object
#SVM's rbf kernel gives highest accuracy in this classification problem.
text_clf = Pipeline([('vect', CountVectorizer()), ('tfidf', TfidfTransformer()), ('clf', SVC(kernel='rbf'))])

#train model
text_clf.fit(X_train, y_train)


#predict class form test data 
predicted = text_clf.predict(X_test)


# In[153]:


text_clf2 = Pipeline([('vect', CountVectorizer()), ('tfidf', TfidfTransformer()), ('clf', SVC(kernel='poly'))])

#train model
text_clf2.fit(X_train, y_train)


#predict class form test data 
predicted2 = text_clf2.predict(X_test)


# In[154]:


poly_accuracy = accuracy_score(y_test, predicted2)
poly_f1 = f1_score(y_test, predicted2, average='weighted')
print('Accuracy (Polynomial Kernel): ', "%.2f" % (poly_accuracy*100))
print('F1 (Polynomial Kernel): ', "%.2f" % (poly_f1*100))


# In[155]:


rbf_accuracy = accuracy_score(y_test, predicted)
rbf_f1 = f1_score(y_test, predicted, average='weighted')
print('Accuracy (RBF Kernel): ', "%.2f" % (rbf_accuracy*100))
print('F1 (RBF Kernel): ', "%.2f" % (rbf_f1*100))


# ## Saving Model

# In[156]:


model.save('LSTM_Model')


# In[157]:


model.save('text_clf')


# In[158]:


model.save('text_clf2')


# In[195]:


model.save('model1')


# In[ ]:


# new_model = tf.keras.models.load_model('saved_model/my_model')


# ## Semantic Extraction

# In[ ]:





# In[69]:


client = TextRazor("94f38f73b57ec13c8494acd80a6af0fda64aa2737e397b787bbae8f7", extractors=["entities"])
response = client.analyze("Obama attends vigil for Boston Marathon bombing victims.")

# response.entities()
for entity in response.entities():
# #     line = b" ".join(entity)
    print(entity.id, entity.relevance_score, entity.confidence_score, entity.freebase_types)


# In[ ]:





# In[ ]:




