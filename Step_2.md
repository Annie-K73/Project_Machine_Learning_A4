# *Week 2 - Raw data analysis, preprocessing and baseline*

## Raw data analysis

### **1. Dataset**

The dataset chosen for this project comes from **Kaggle** and it features 5 columns describing news articles and classifying them as *Real* or *Fake*.

The five column are the following:
 - ***index***: Counts the entry number as an **`int`**
 - ***title***: Stores the title of the article for the row as a **`str`**. It sometimes specifies the origin of the article (i.e. Reuters for instance)
 - ***text***: Contains the body of the article as a **`str`**.
 - ***subject***: Specifies the general type of article (News, politics, etc) as **`str`**.
 - ***class***: Indicates if the article is *Real* or *Fake* as **`str`**.
 - ***date***: Stores the date of publication of the article as **`str`**.

### **2. Formatting**

The first task, before converting each row to numerical features, is to have the same format within each column.  
First of all, research of **NaN values** is needed. Fortunately, no such values are present in the dataset and all cells contain a value. The duplicates along the **`title`** and **`text`** features are dropped. All features however do not necessarily share the same format.  

For the **index** column, there is no format issue as it is all numbers and no cell is missing. Therefore it can directly be cast as an **`int`** and passed as a **`Pandas DataFrame`** index.  

The **`title`** feature contains several formatting issues. Mainly, some entries consist of only hyperlinks for all values as some articles originate from videos or twitter threads. They have to be removed as they do not constitute meaningful information in themselves and there are only 5 rows that fit this problem.  
The second issue is the article format as around **~2800** article titles contain th flag "**[Video]**" in them and it has to be removed as well. For this specific issue, the *video* flag is extracted to another column, added to the dataset, named **`news_format`** that tracks whether the article originates from a video or from text.

The **`text`** feature suffered similar problems, especially with hyperlinks that were present inside the text rather than all over the column. They are however ignored by the sentence vectorization so it is not that much of a problem.  
As for any flags that lie in this feature, the most important is the article source. All articles originating from *Reuters* for instance have a format that pollites actual information. Since it constitutes bias in the model training, it is removed from the row entirely. Artifacts from this source may still exist. Other sources include blogs, posts and isolated outlets that are tricky to identify, but fortunately represent a small part of the dataset, **~6%**.

The **`subject`** column is very consistant, on par with the **`index`** column, in that so it has no formatting issues and consists of **8 categories**. Since these are **`str`**, they are encoded with **OneHotEncoder** to be cast into integers, which effectively separates each category and keeps the count, therefore it loses no information.

The **`class`** column also appears well-formatted. It consists of binary values, *Real* or *Fake* stored as **`str`**. Since the goal here is to identify fake article, the *Fake* label is replaced by 1 and the *Real* label by 0. The dataset is pretty balanced with **~53% real news** and **~47% fake news**.

Finally the **`date`** column has two main formats, the **month day, year** and **day-month-year**. Both are broken down into month, day, and year features. In order to convert them into numbers, it is necessary to take into account their different cycles (i.e. 12 for months), which is why they are scaled with sine and cosine functions to be as unbiased as possible. This results in the creation of features **`month_sin`**, **`month_cos`**, **`day_sin`** and **`day_cos`**, all float.

## Pre-processing

### **1. Text Vectorization**

The **`title`** and **`text`** features have to be converted into numbers after formatting. For that, the **TF-IDF** method is applied, mainly for the following reasons:
 - It works well with classifiers
 - Itis directly implemented as an **`scikit-learn`** sub-library  

It works by computing the ocurence of a word within a document, assuming that a somewhat rare word is probably very relevant to the information of the document it comes from, and that an isolated word is probably irrelevant to that information.  
Furthermore, its **`Python`** implementation allows to filter small words or very isolated ones.

The code snippet using **TF-IDF** is the following:
```python
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
    min_df=5,
    sublinear_tf=True,
)
```
The vectorizer does contain a few drawbacks such as lowercasing everything which loses information especially in the context of clickbait content in fake news but offers advantages that outweigh them. The result is a matrix containing a specified number of words (here 5000) with a relevance score that can be used as the training data. This matrix is later given to the model through a Pipeline.

### **2. Imbalance correction**

Although the dataset does not show a significant imbalance (cf. 53% vs 47%), it is efficient to prevent underfitting from the model due to any descrepancy in the target class. As such, three techniques can be used to change that imbalance:
 - **Tomek Links**, which removes majority points paired with minority neighbors
 - **NearMissV1**, which makes the balance even but loses information by cutting into the majority class
 - and **CNN**, which condenses the majority to a minimal consistent subset.

The **Tomek Links**, although the least impactful, do not require a lot of computation and are therefore the applied imbalance correction for the baseline model.

## Model selection and metrics

The current baseline model is a **`DummyClassifier`** as the worst possible options. Since it guesses randomly, its accuracy score matches the distribution, about **53%** correct.

Other classifiers will be tested in step 3, mainly:
 - **`LogisticRegression`**
 - **`LinearSVC`**
 - **`MultinomialNB`**
 - **`RandomForestClassifier`**
 - **`SGDClassifier`**  

The main metric will be the **F1-score** as well as the **Precision**, because they respectively measure the relevant information and the true positives, i.e. the actual frauds, which is the goal of the model. In a way, the accuracy is still an acceptable metric since the dataset is not too imbalanced. It is important to keep in mind however that the accuracy should always be above the dummy performance, which the class distribution or about 53%.