from catboost import CatBoostRegressor
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import OneHotEncoder
from numpy import ndarray

"""
 Внимание!
 В проверяющей системе имеется проблема с catboost.
 При использовании этой библиотеки, в скрипте с решением необходимо инициализировать метод с использованием `train_dir` как показано тут:
 CatBoostRegressor(train_dir='/tmp/catboost_info')
"""


def encode_cat(data_train, data_test, column):
    data_train[column] = data_train[column].apply(lambda x: x if isinstance(x, list) else ["None"])
    data_test[column] = data_test[column].apply(lambda x: x if isinstance(x, list) else ["None"])
    texts_train = data_train[column].apply(lambda x: ' '.join(map(str, x)))
    texts_test = data_test[column].apply(lambda x: ' '.join(map(str, x)))
    vect = CountVectorizer()
    vect.fit(pd.concat([texts_train, texts_test]))
    encoded_train = vect.transform(texts_train).toarray()
    encoded_test = vect.transform(texts_test).toarray()
    for i in range(encoded_train.shape[1]):
        data_train[f"{column}_{i}"] = encoded_train[:, i]
        data_test[f"{column}_{i}"] = encoded_test[:, i]


def encode_gender(data_train, data_test, column):
    encoder = OneHotEncoder(sparse=False)
    encoder.fit(data_train[column].astype(str).values.reshape(-1, 1))
    train_encoded = encoder.transform(data_train[column].astype(str).values.reshape(-1, 1))
    test_encoded = encoder.transform(data_test[column].astype(str).values.reshape(-1, 1))
    for i in range(train_encoded.shape[1]):
        data_train[f"{column}_{i}"] = train_encoded[:, i]
        data_test[f"{column}_{i}"] = test_encoded[:, i]
    data_train.drop(columns=[column], inplace=True)
    data_test.drop(columns=[column], inplace=True)


def train_model_and_predict(train_file: str, test_file: str) -> ndarray:
    """
    This function reads dataset stored in the folder, trains predictor and returns predictions.
    :param train_file: the path to the training dataset
    :param test_file: the path to the testing dataset
    :return: predictions for the test file in the order of the file lines (ndarray of shape (n_samples,))
    """
    df_train = pd.read_json(train_file, lines=True)
    df_test = pd.read_json(test_file, lines=True)
    for column in ['genres', 'directors', 'filming_locations', 'keywords']:
        encode_cat(df_train, df_test, column)
        del df_train[column]
        del df_test[column]
    for i in range(3):
        encode_gender(df_train, df_test, f"actor_{i}_gender")
    y_train = df_train["awards"]
    del df_train["awards"]
    test_parameters = {"n_estimators": 1000, "max_depth": 8, "learning_rate": 0.1, "train_dir": '/tmp/catboost_info'}
    regressor = CatBoostRegressor(**test_parameters)
    regressor.fit(df_train.to_numpy(), y_train.to_numpy())
    return regressor.predict(df_test.to_numpy())
