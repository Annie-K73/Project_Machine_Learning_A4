# Error 1, TF-IDF fit transform before model fitting

After asking the AI about TF-IDF utilization, the following code was provided:

```python
tfidf = TfidfVectorizer(
    lowercase=True,          # default
    stop_words="english",
    ngram_range=(1, 2),      # unigrams + bigrams ("fake news", "breaking")
    max_features=20000,      # cap vocabulary, prevents memory blowup
    min_df=3,                # ignore words appearing in <3 documents
    sublinear_tf=True,       # log-scaled term frequency, usually helps
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",  # words of 2+ letters (drops digits & punctuation)
)

X_text = tfidf.fit_transform(df["full_text"])
print(X_text.shape)              # (n_articles, n_features)
# tfidf.get_feature_names_out()  # the vocabulary




# Full pipeline mixing text + categorical + numeric columns

y = df["label"]  # 0/1 or "real"/"fake"

X_train, X_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, stratify=y, random_state=42
)

preprocess = ColumnTransformer([
    ("text",  tfidf, "full_text"),
    ("cat",   OneHotEncoder(handle_unknown="ignore"), ["subject"]),
    ("nums",  "passthrough", ["text_length", "title_length"]),  # optional extras
])

model = Pipeline([
    ("prep",  preprocess),
    ("clf",   LogisticRegression(max_iter=1000, C=1.0)),
])

model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

However, the TF-IDF fitting is clearly performed before fitting the model, which introduces data leakage. The solution was to scale the data usinf the TF-IDF and efterwards fitting the model on that data rather than fitting with the TF-IDF.


# Prompt 2, Wrong dataset assumption

The AI incorrectly assumed the dataset had a "source" column, whereas no such column exists.

``` python
from sklearn.model_selection import StratifiedGroupKFold

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    groups=X_train["source"],
    scoring="f1",
    n_jobs=-1
)
```

The group selected was another column for the cross_val_score.

# Prompt 3

The AI suggests to fill an entire column with "unknown" as the column doesn't exist when trying to extract document sources from the dataset.

``` python
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X_train,
    y_train,
    groups=X_train["source_domain"].fillna("unknown"),
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

print("Grouped CV:", scores)
print("Mean:", scores.mean())
```