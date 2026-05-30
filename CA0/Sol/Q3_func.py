import nltk
import csv
import re
import string
import numpy as np
from collections import defaultdict
from nltk.corpus import stopwords

def clean_text(text):
    re.sub("[^-9A-Za-z ]", "" , text)
    text = "".join([i.lower() for i in text if i not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    words = tokens[1:]
    words = [word for word in words if word.isalpha()]

    return words

def read_and_process_file(file_path):
    with open(file_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        data = []
        next(reader)
        for row in reader:
            try:
                cleaned_text = clean_text(row[0])
                data.append((cleaned_text, int(row[1])))
            except ValueError:
                continue
    return data

def bag_of_words_maker(train_data):
    spam_bow = defaultdict(int)
    not_spam_bow = defaultdict(int)

    all_words = set()
    for words, label in train_data:
        all_words.update(words)

    for word in all_words:
        spam_bow[word] = 0
        not_spam_bow[word] = 0

    for words, label in train_data:
        if label == 1:
            for word in words:
                spam_bow[word] += 1
        else:
            for word in words:
                not_spam_bow[word] += 1

    bow = [(word, spam_bow[word], not_spam_bow[word]) for word in all_words]
    return bow

def check_spam(test_email, bow, spam_total_words, not_spam_total_words, alpha):
    pie_spam = 1.0
    pie_not_spam = 1.0
    vocabulary_size = len(bow)

    for word in test_email:
        spam_count = 0
        not_spam_count = 0
        if word in bow['word']:
            word_index = np.where(bow['word'] == word)[0][0]
            spam_count = bow['spam_count'][word_index]
            not_spam_count = bow['not_spam_count'][word_index]
        
        pie_spam *= (spam_count + alpha) / (spam_total_words + alpha * vocabulary_size)
        pie_not_spam *= (not_spam_count + alpha) / (not_spam_total_words + alpha * vocabulary_size)

    return pie_spam > pie_not_spam

def check_spam_logarithm(test_email, bow, spam_total_words, not_spam_total_words, alpha):
    pie_spam = 0.0
    pie_not_spam = 0.0
    vocabulary_size = len(bow)

    for word in test_email:
        if word in bow['word']:
            word_index = np.where(bow['word'] == word)[0][0]
            spam_count = bow['spam_count'][word_index]
            not_spam_count = bow['not_spam_count'][word_index]
        else:
            spam_count = 0
            not_spam_count = 0

        pie_spam += np.log((spam_count + alpha) / (spam_total_words + alpha * vocabulary_size))
        pie_not_spam += np.log((not_spam_count + alpha) / (not_spam_total_words + alpha * vocabulary_size))

    return pie_spam > pie_not_spam

def remove_stop_words(bow, stop_words):
    bow_cleaned_up = [(word, spam_count, not_spam_count) for word, spam_count, not_spam_count in bow if word not in stop_words]
    return bow_cleaned_up

def remove_stop_words_from_email(email, stop_words):
    return [word for word in email if word not in stop_words]