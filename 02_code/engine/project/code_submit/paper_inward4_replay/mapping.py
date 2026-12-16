from pathlib import Path
import joblib
import numpy as np
from . import core as c
from code_submit.paper_hospital_replay.adaptation_controls import fit_cal, pred_cal
METHODS = ['RIDGE-10', 'KRR-1', 'PLS-2', 'SVR-1', 'MLP-8', 'TT-SMALL']
_ENV = None
