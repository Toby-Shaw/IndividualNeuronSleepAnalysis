# ------------------------
#Library of Alexandria
# ------------------------

import numpy as np
import glob
import natsort
from natsort import natsorted
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams.update({'font.family':'DejaVu Sans'})
from matplotlib.widgets import SpanSelector
import matplotlib.dates as mdates
import matplotlib.patches as patches
from matplotlib.colors import PowerNorm
from matplotlib.widgets import Button
import os
import os.path as op
from pathlib import Path
import scipy
from scipy import stats
from scipy.stats import zscore
import scipy.signal as signal
from scipy import stats,signal,integrate
from scipy.signal import butter, filtfilt, cheby1,hilbert
from scipy.ndimage import gaussian_filter1d
from statsmodels.regression.linear_model import yule_walker as sm_yw
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn import metrics, preprocessing
from sklearn.feature_selection import RFE
import imblearn
from imblearn import over_sampling
from imblearn.under_sampling import RandomUnderSampler
from scipy.stats import ks_2samp
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
import tkinter as tk
from tkinter import simpledialog
import joblib
from copy import deepcopy as cdc
import time
import datetime
today = datetime.datetime.today().strftime('%Y-%m-%d')
from datetime import datetime, timedelta
import seaborn as sns
import neuraltoolkit as ntk
import james_work as jmw
import re
import elephant
#import criticality as cr
#from criticality import pvaluenew2 as pv
#from criticality import exclude as ex
from PIL import Image
from IPython.display import display
from IPython.display import display, clear_output
from tqdm import tqdm
from scipy.stats import sem
import pickle
import time
import logging
from helper_functions_math_addons import *
from helper_functions_file_handling import *
from imblearn.over_sampling import SMOTE
from collections import Counter
from threadpoolctl import threadpool_info, threadpool_limits
from alternateMLPClassifier import AlternateMLPClassifier
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

#Calculate the balance for a single grouping, based on means squared error (I believe)
def calculate_balance_for_group(grouping, animal_to_units, animal_ordered):
    vals = []
    for group in grouping:
        vals.append(np.average([animal_to_units[animal_ordered[group[i]]] for i in range(len(group))]))
    min_ind = vals.index(min(vals))
    
    #Add in zbr113 to smallest grouping as tacked on guy, guarantees that zbr113 added to minimal group will minimize error
    vals[min_ind] = (vals[min_ind]*4 + animal_to_units['zbr113'])/5
    total_avg = np.average(vals)
    distance = sum([abs(vals[i]-total_avg)**2 for i in range(4)])
    return distance, min_ind

#Get all balancing values for every single permutation option
def get_balancing_for_animal_groupings(total_options, animal_to_units, animal_ordered):
    results = {'grouping':[], 'balance':[], 'tack_on_ind':[], 'to_animal':[]}
    for layout in tqdm(total_options):
        bal, min_ind = calculate_balance_for_group(layout, animal_to_units, animal_ordered)
        results['grouping'].append(layout)
        results['balance'].append(bal)
        results['tack_on_ind'].append(min_ind)
        animal_layout = []
        for group in layout:
            animal_layout.append([animal_ordered[group[i]] for i in range(len(group))])
        animal_layout[min_ind].append('zbr113')
        results['to_animal'].append(animal_layout)
    results = pd.DataFrame(results)
    return results

#Recursive permutations by group method, not sure why I bothered making this but it was sort of interesting
def permutations(*groups):
    result = []
    if len(groups)==1:
        return [[i] for i in groups[0]]
    base_groups = permutations(*groups[1:])
    for i, val in enumerate(groups[0]):
        for ind, li in enumerate(base_groups):
            addon = [val, *li]
            result.append(addon)
    return result

#Get the actual numbers of whatever value you were using per group (1080 neurons per for example)
def animal_layout_to_descriptive(layout, animal_to_units):
    totals = []
    for row in layout:
        totals.append(sum([animal_to_units[row[i]] for i in range(len(row))]))
    return totals
#Check that the layout you have actually works in terms of having one from each geno/age grouping
def check_layout_for_legal(layout, df):
    for row in layout:
        wy, wo, ay, ao = 0,0,0,0
        for animal in row:
            if (df[df.animal==animal].geno.iloc[0]=='wt') and (df[df.animal==animal].age_group.iloc[0]=='young'):
                wy+=1
            elif (df[df.animal==animal].geno.iloc[0]=='app_ps1' and df[df.animal==animal].age_group.iloc[0]=='old'):
                ao+=1
            elif df[df.animal==animal].geno.iloc[0]=='wt' and df[df.animal==animal].age_group.iloc[0]=='old':
                wo+=1
            else: 
                if animal != "zbr113":
                    ay += 1
        if not (wy==wo==ay==ao): return False
    return True