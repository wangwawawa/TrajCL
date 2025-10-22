import logging
import os
import time
import math
import random
import numpy as np
from itertools import tee
from pynvml import *
import psutil
from sklearn.preprocessing import label_binarize
from datetime import datetime, timezone, timedelta
import pickle5 as pickle

nvmlInit() # need initializztion here


def mean(x):
    if x == []:
        return 0.0
    return sum(x) / len(x)


def std(x):
    return np.std(x)


def minmax_norm(v, minv, maxv):
    return (v-minv) / (maxv-minv) + 1


def truncated_rand(mu = 0, sigma = 0.5, factor = 100, bound_lo = -100, bound_hi = 100):
    # using the defaults parameters, the success rate of one-pass random number generation is ~96%
    # gauss visualization: https://www.desmos.com/calculator/jxzs8fz9qr?lang=zh-CN
    while True:
        n = random.gauss(mu, sigma) * factor
        if bound_lo <= n <= bound_hi:
            break
    return n


def pairwise(iterable):
    a, b = tee(iterable)
    next(b, None)
    return zip(a, b)


def l2_distance(lon1, lat1, lon2, lat2):
    return math.sqrt( (lon2 - lon1) ** 2 + (lat2 - lat1) ** 2 )


def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat/2.0)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2.0)**2
    c = 2 * math.asin(math.sqrt(a))
    return c * 6367 * 1000


# distance between two points on Earth using their latitude and longitude
def haversine_np(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return c * 6367 * 1000


# radian of the segment
def radian(lon1, lat1, lon2, lat2):
    dy = lat2 - lat1
    dx = lon2 - lon1
    r = 0.0

    if dx == 0:
        if dy >= 0:
            r = 1.5707963267948966 # math.pi / 2
        else: 
            r = 4.71238898038469 # math.pi * 1.5
        return round(r, 3)
    
    r = math.atan(dy / dx)
    # angle_in_degrees = math.degrees(angle_in_radians)
    if dx < 0:
        r = r + 3.141592653589793
    else:
        if dy < 0:
            r = r + 6.283185307179586
        else:
            pass
    return round(r, 3)


# ref: TrjSR
def lonlat2meters(lon, lat):
    semimajoraxis = 6378137.0
    east = lon * 0.017453292519943295
    north = lat * 0.017453292519943295
    t = math.sin(north)
    return semimajoraxis * east, 3189068.5 * math.log((1 + t) / (1 - t))


# code ref: TrjSR
def meters2lonlat(x, y):
    semimajoraxis = 6378137.0
    lon = x / semimajoraxis / 0.017453292519943295
    t = math.exp(y / 3189068.5)
    lat = math.asin((t - 1) / (t + 1)) / 0.017453292519943295
    return lon, lat


def dump_config_to_strs(file_path):
    # return list
    lines = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith('from') or line.startswith('import') or line.startswith('#') \
                    or line.strip() == '':
                continue
            lines.append(line.strip())
    return lines


def log_file_name():
    dt = datetime.now(timezone(timedelta(hours=8)))
    return dt.strftime("%Y%m%d_%H%M%S") + '.log'


# torch: number of parameters 
def num_of_model_params(models):
    n = 0
    if type(models) == list:
        for model in models:
            n += sum(p.numel() for p in model.parameters() if p.requires_grad) 
    else:
        n = sum(p.numel() for p in models.parameters() if p.requires_grad)
    return n


class Metrics:
    def __init__(self):
        self.dic = {} # {a:[], b:[], ...}
   
    def __str__(self) -> str:
        s = ''
        kvs = list(self.mean().items()) # + list(self.std().items())
        for i, (k, v) in enumerate(kvs):
            if i != 0:
                s += ','
            s = s + '{}={:.6f}'.format(k, v)
        return s

    def add(self, d_: dict):
        for k, v in d_.items():
            self.dic[k] = self.dic.get(k, []) + [v]
    
    def get(self, k):
        return self.dic.get(k, [])
    
    def mean(self, k = None):
        if type(k) == str:
            return mean(self.get(k)) # division by zero
        dic_mean = {}
        for k, v in self.dic.items():
            dic_mean[k] = mean(v)
        return dic_mean

    def std(self, k = None):
        if type(k) == str:
            return std(self.get(k)) # division by zero
        dic_mean = {}
        for k, v in self.dic.items():
            dic_mean[k] = std(v)
        return dic_mean


class SemanticLookup:
    def __init__(self, feature_dim: int, default_value: float = 0.0, mapping: dict = None, default_vector=None):
        self.feature_dim = int(feature_dim)
        self.default_value = float(default_value)

        if default_vector is not None:
            default_arr = np.asarray(default_vector, dtype=np.float32).reshape(-1)
        else:
            default_arr = np.full((self.feature_dim,), self.default_value, dtype=np.float32)

        if self.feature_dim == 0:
            default_arr = np.zeros((0,), dtype=np.float32)
        elif default_arr.size < self.feature_dim:
            pad_width = self.feature_dim - default_arr.size
            default_arr = np.pad(default_arr, (0, pad_width), mode='constant', constant_values=self.default_value)
        elif default_arr.size > self.feature_dim:
            default_arr = default_arr[:self.feature_dim]

        self.default = default_arr.astype(np.float32)
        self.mapping = {}

        if mapping:
            for key, value in mapping.items():
                try:
                    idx = int(key)
                except (TypeError, ValueError):
                    continue
                self.mapping[idx] = self._normalize(value)

    def _normalize(self, value):
        if self.feature_dim == 0:
            return np.zeros((0,), dtype=np.float32)

        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.size < self.feature_dim:
            pad_width = self.feature_dim - arr.size
            arr = np.pad(arr, (0, pad_width), mode='constant', constant_values=self.default_value)
        elif arr.size > self.feature_dim:
            arr = arr[:self.feature_dim]
        return arr.astype(np.float32)

    def get(self, key):
        if self.feature_dim == 0:
            return self.default
        try:
            idx = int(key)
        except (TypeError, ValueError):
            return self.default
        return self.mapping.get(idx, self.default)

    def is_active(self):
        return self.feature_dim > 0


def load_semantic_lookup(file_path: str, feature_dim: int, default_value: float = 0.0):
    feature_dim = int(feature_dim)
    lookup = SemanticLookup(feature_dim, default_value)

    if feature_dim <= 0:
        logging.info("Semantic features are disabled because feature_dim <= 0.")
        return lookup

    if not os.path.exists(file_path):
        logging.warning("Semantic feature file not found: %s. Falling back to default vectors.", file_path)
        return lookup

    try:
        with open(file_path, 'rb') as fh:
            data = pickle.load(fh)
    except Exception as exc:
        logging.warning("Failed to load semantic feature file %s (%s). Falling back to defaults.", file_path, exc)
        return lookup

    mapping = {}
    default_vector = None

    if isinstance(data, dict):
        default_vector = data.get('__default__', None)
        for key, value in data.items():
            if key == '__default__':
                continue
            mapping[key] = value
    else:
        if hasattr(data, 'detach'):
            data = data.detach().cpu().numpy()
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2:
            logging.warning("Semantic feature file %s must be a 2D array; got shape %s. Using defaults instead.", file_path, data.shape)
            return lookup
        for idx, row in enumerate(data):
            mapping[idx] = row

    lookup = SemanticLookup(feature_dim, default_value, mapping, default_vector)
    logging.info("Loaded semantic features from %s (#cells=%d, dim=%d).", file_path, len(lookup.mapping), feature_dim)
    return lookup


class Timer(object):
    _instance = None
    _last_t = 0.0

    def __new__(cls, *args, **kw):
        if cls._instance is None:
            cls._instance = object.__new__(cls, *args, **kw)
        return cls._instance

    def __init__(self):
        self._last_t = time.time()

    def tick(self):
        _t = time.time()
        _delta = _t - self._last_t
        self._last_t = _t
        return _delta

timer = Timer()


class GPUInfo:

    _h = nvmlDeviceGetHandleByIndex(0)

    @classmethod
    def mem(cls):
        info = nvmlDeviceGetMemoryInfo(cls._h)
        return info.used // 1048576, info.total // 1048576 # in MB

class RAMInfo:
    @classmethod
    def mem(cls):
        return int(psutil.Process(os.getpid()).memory_info().rss / 1048576) # in MB
