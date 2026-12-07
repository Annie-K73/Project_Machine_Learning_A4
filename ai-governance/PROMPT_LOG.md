# Prompt 1

I have a pandas dataset about news articles and I am working on a model that would be able to predict whether a given article is real or fake news. Here is the pipeline I have after formatting the data:

Here is my current pipeline, it takes roughly 2 minutes to executes. Is there any way to get it to run faster? Additionally, the cross_val_score returns a value close to 98%, and I still don't know if it indicates success or data leakage at this point.

tfidf = TfidfVectorizer(
    lowercase=True, # lowercases everything, looses information but more practical
stop_words="english",
ngram_range=(1, 2), # unigrams + bigrams
max_features=2000, # cap vocabulary
min_df=5, # ignore words appearing in lt 5 documents
sublinear_tf=True, # log-scale
)


X_text = tfidf.fit_transform(train_data["full_text"])
print(X_text.shape)

y = train_data["class"]
X_train, X_test, y_train, y_test = train_test_split(
train_data, y, test_size=0.2, stratify=y, random_state=42
)
preprocess = ColumnTransformer([("text", tfidf, "full_text"),
("nums",  StandardScaler(), ["year", "month_sin", "month_cos", "day_sin", "day_cos"])
])
model = Pipeline([
("prep",  preprocess),
("clf",   SGDClassifier(loss="log_loss"))
])
model.fit(X_train, y_train)
print(cross_val_score(model, X_train, y_train, cv=5, scoring="f1"))

# Prompt 2, following the data leakage identification

There is evidently still data leakage as all metrics on the testing classification report show 0.99 everywhere although the mean F1-score in training is closer to 0.98. What is the possible cause? I haven't been able to separate the sources from the text by the way, as there is no list provided with the dataset, if you can write a program to extract them, it would be much better for the pipeline.

# Prompt 3, giving the specific logs of the model words selection

After implementing the article, the metrics stay around 97% although it lost about 1% on text-only. I tried with title and it returns around 93% on metrics (I also cleaned the titles). Combined, it gets back to 98%. Below are the most important features for text only after cleaning :   
Most predictive of class 1:
                 word  coefficient  
7112             read     7.553166  
3810              gop     6.050793  
4796             just     5.874644  
1792              com     5.533025  
9722            watch     5.440352  
6742  president obama     4.451704  
5750               mr     4.357918  
6020            obama     4.279258  
585           america     4.186960  
5133             like     4.109766  
4105          hillary     4.009221  
3280             fact     3.927445  
6746  president trump     3.922860  
2589             didn     3.921133  
7321              rep     3.884383  
9584            video     3.857515  
9375      twitter com     3.801814  
8004              sen     3.743199  
6500              pic     3.536471  
6501      pic twitter     3.505709  
2257            daily     3.467643  
2728            doesn     3.388945          
587          american     3.306506  
3060           entire     3.174777  
6762            press     3.162292  
4621             isis     3.086537  
4633              isn     3.059576  
387          actually     3.019175  
327         according     2.882334  
599         americans     2.802480  

Most predictive of class 0:  
                       word  coefficient  
7700                   said   -14.881136  
6735       president donald    -6.744313  
9057                   told    -4.934313  
5988                    nov    -4.536750  
7781         said statement    -4.269538  
7347              reporters    -4.038920  
9760              wednesday    -3.906969  
9067         told reporters    -3.884455  
8430              spokesman    -3.842646  
7361             republican    -3.649601  
9345                tuesday    -3.368874  
1814                comment    -3.205565  
5907        news conference    -3.081390  
9291             trump said    -3.054086  
6301             parliament    -3.043619  
6732       president barack    -3.030727  
9013               thursday    -3.007601  
2435             democratic    -2.916167  
8518              statement    -2.903628  
2926               election    -2.899654  
1117                 bit ly    -2.837011  
5272                     ly    -2.819053  
4193  house representatives    -2.814441  
6429                percent    -2.804706  
7353        representatives    -2.801094  
5705                  month    -2.731973  
3635                 friday    -2.690496  
5605               minister    -2.685720  
8436            spokeswoman    -2.679057  
5989           nov election    -2.625075  

# Prompt 4

Running the models with the subject column alone results in 100% on all metrics. I get 67% with all date metrics alone (year + month + day in cyclic encoding) and I get around 96-97% with text only after removing the first paragraph and the reuters source. Can you look further into the pipeline through the TF-IDF and text cleaning functions what might hint to target feature leakage ? 