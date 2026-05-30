import numpy as np
import matplotlib.pyplot as plt

np.random.seed(549)

def basic_chance(p):
    random_number = np.random.rand()
    if random_number >= (1-p):
        return 1
    else:
        return 0

def correct_most_votes_chance(zeros, ones, p):
    if ones > zeros:
        return (p**ones * (1-p)**zeros) / (p**ones * (1-p)**zeros + p**zeros * (1-p)**ones)
    else:
        return (p**zeros * (1-p)**ones) / (p**zeros * (1-p)**ones + p**ones * (1-p)**zeros)

def majority_chance(number_of_people, p):
    outcomes = np.array([basic_chance(p) for _ in range(number_of_people)])
    if np.sum(outcomes) > number_of_people/2:
        return 1
    return 0

def calculate_accuracy(number_of_tests, p, number_of_people):
    outcomes = np.array([majority_chance(number_of_people, p) for _ in range(number_of_tests)])
    return np.sum(outcomes) / number_of_tests

def all_correct_test(p, number_of_people):
    outcomes = np.array([basic_chance(p) for _ in range(number_of_people)])
    if np.sum(outcomes) >= (number_of_people/2)+1 :
        return 1
    else:
        return 0

def all_correct(p, number_of_people, number_of_tests):
    outcomes = np.array([all_correct_test(p, number_of_people) for _ in range(number_of_tests)])
    if np.sum(outcomes) == number_of_tests :
        return 1
    else:
        return 0

def calculate_accuracy_p_and_n(n_and_p):
    n,p = n_and_p
    return calculate_accuracy(100,p,int(n))

